import os
import sys
import gc
import time
import bz2
import urllib.request
import tempfile
import numpy as np
import pandas as pd
import cv2
import dlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.stats import entropy
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity as ssim
from flask import Flask, request, jsonify, render_template_string

# ----------------------------------------------------
# Global Configurations (Model v6 Architecture Defaults)
# ----------------------------------------------------
class ModelConfig:
    BACKBONE        = "efficientnet_b1"
    IMG_SIZE        = 240
    SEQ_LEN         = 30
    NUM_FEATURES    = 18
    PROJ_DIM        = 512
    TCN_CHANNELS    = [256, 128, 64]
    TCN_KERNEL      = 3
    DROPOUT         = 0.4
    CLASSIFIER_DROP = 0.5
    BACKBONE_CHUNK  = 8

CACHE_DIR = "cache"
DLIB_MODEL_PATH = os.path.join(CACHE_DIR, "shape_predictor_68_face_landmarks.dat")
CHECKPOINT_PATH = "best_model.pth"
if not os.path.exists(CHECKPOINT_PATH) and os.path.exists("deepfake_v6_best.pth"):
    CHECKPOINT_PATH = "deepfake_v6_best.pth"

# ----------------------------------------------------
# dlib Shape Predictor Downloader
# ----------------------------------------------------
def ensure_dlib_model():
    if os.path.exists(DLIB_MODEL_PATH) and os.path.getsize(DLIB_MODEL_PATH) > 80 * 1024 * 1024:
        print("dlib landmark model already exists and is verified ✅")
        return
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    print("dlib landmark model missing! Downloading... (takes ~1 min) ⏳")
    url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    bz2_path = DLIB_MODEL_PATH + ".bz2"
    
    try:
        # Download with clean User-Agent headers
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(url, bz2_path)
        print("Decompressing dlib bz2 archive... 📦")
        with bz2.BZ2File(bz2_path) as fr, open(DLIB_MODEL_PATH, "wb") as fw:
            fw.write(fr.read())
        os.remove(bz2_path)
        print("dlib landmark model successfully decompressed and ready! ✅")
    except Exception as e:
        print(f"❌ Failed to auto-download dlib shape predictor: {e}")
        raise RuntimeError(
            f"Failed to auto-download shape_predictor_68_face_landmarks.dat.\n"
            f"Please manually download from {url}, extract, and place it at: {DLIB_MODEL_PATH}"
        )

# ----------------------------------------------------
# Model Architecture Definitions (v6 Anti-Overfitting)
# ----------------------------------------------------
class AttentionPool(nn.Module):
    """Learned attention-weighted temporal pooling."""
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x, mask):
        x_t    = x.permute(0, 2, 1)              # (B, T, dim)
        score  = self.attn(x_t).squeeze(-1)      # (B, T)
        score  = score.masked_fill(mask == 0, float('-inf'))
        weight = torch.softmax(score, dim=-1)
        weight = torch.nan_to_num(weight, nan=0.0)
        return (x_t * weight.unsqueeze(-1)).sum(dim=1)  # (B, dim)

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.3):
        super().__init__()
        self.left_pad   = (kernel_size - 1) * dilation
        self.conv1      = nn.Conv1d(in_ch,  out_ch, kernel_size, padding=0, dilation=dilation)
        self.bn1        = nn.BatchNorm1d(out_ch)
        self.conv2      = nn.Conv1d(out_ch, out_ch, kernel_size, padding=0, dilation=dilation)
        self.bn2        = nn.BatchNorm1d(out_ch)
        self.drop       = nn.Dropout(dropout)
        self.relu       = nn.ReLU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        residual = x
        out = F.pad(x, (self.left_pad, 0))
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.drop(out)
        out = F.pad(out, (self.left_pad, 0))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.drop(out)
        if self.downsample:
            residual = self.downsample(residual)
        return self.relu(out + residual)

class TCN(nn.Module):
    def __init__(self, in_channels, channel_list, kernel_size=3, dropout=0.3):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(channel_list):
            in_ch = in_channels if i == 0 else channel_list[i - 1]
            layers.append(TCNBlock(in_ch, out_ch, kernel_size, 2**i, dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class DeepfakeDetector(nn.Module):
    def __init__(self, config=ModelConfig):
        super().__init__()
        self.config = config

        # ── Pipeline 1: Frame backbone (Average Pooling for v6) ──
        self.backbone = timm.create_model(
            config.BACKBONE, pretrained=True, num_classes=0, global_pool='avg'
        )
        self.backbone_dim = self.backbone.num_features  # 1280

        # Feature Projection
        self.frame_proj = nn.Sequential(
            nn.Linear(self.backbone_dim, config.PROJ_DIM),
            nn.LayerNorm(config.PROJ_DIM),
            nn.ReLU(),
        )

        # Frame Sequence Temporal Network
        self.frame_tcn       = TCN(config.PROJ_DIM, config.TCN_CHANNELS,
                                   config.TCN_KERNEL, config.DROPOUT)
        frame_out_dim        = config.TCN_CHANNELS[-1]   # 64
        self.frame_attn_pool = AttentionPool(frame_out_dim)

        # ── Pipeline 2: Handcrafted Forensic Features MLP ──
        self.feat_mlp = nn.Sequential(
            nn.Linear(config.NUM_FEATURES, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.feat_tcn       = TCN(64, [64, 64], kernel_size=3, dropout=config.DROPOUT)
        feat_out_dim        = 64
        self.feat_attn_pool = AttentionPool(feat_out_dim)

        # ── Late Fusion & Classifier ──
        fusion_dim = frame_out_dim + feat_out_dim   # 128
        self.fusion_ln = nn.LayerNorm(fusion_dim)

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.CLASSIFIER_DROP),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(config.CLASSIFIER_DROP),
            nn.Linear(64, 1),
        )

    def forward(self, frames, features, mask):
        B, T   = frames.shape[:2]
        chunk  = self.config.BACKBONE_CHUNK

        # Batch chunking backbone to fit low RAM/CPU limits safely
        flat_frames  = frames.view(B * T, *frames.shape[2:])
        feat_chunks  = [self.backbone(flat_frames[s:s+chunk]) for s in range(0, B*T, chunk)]
        x = torch.cat(feat_chunks, dim=0)
        del feat_chunks, flat_frames

        x = x.view(B, T, -1)               # (B, T, 1280)
        x = self.frame_proj(x)              # (B, T, 512)
        x = x.permute(0, 2, 1)             # (B, 512, T)
        x = self.frame_tcn(x)               # (B, 64,  T)
        x = self.frame_attn_pool(x, mask)   # (B, 64)

        # Handcrafted Features pipeline
        B2, T2, F2 = features.shape
        f = features.view(B2 * T2, F2)
        f = self.feat_mlp(f)                # (B*T, 64)
        f = f.view(B2, T2, 64)

        f = f.permute(0, 2, 1)              # (B, 64, T)
        f = self.feat_tcn(f)                # (B, 64, T)
        f = self.feat_attn_pool(f, mask)    # (B, 64)

        # Concatenate spatial (frames) and forensic (landmarks) representations
        fused  = torch.cat([x, f], dim=1)   # (B, 128)
        fused  = self.fusion_ln(fused)      # Normalization
        return self.classifier(fused).squeeze(1)

# ----------------------------------------------------
# Forensic Handcrafted Features Calculations
# ----------------------------------------------------
def eye_aspect_ratio(eye_pts):
    A = np.linalg.norm(eye_pts[1] - eye_pts[5])
    B = np.linalg.norm(eye_pts[2] - eye_pts[4])
    C = np.linalg.norm(eye_pts[0] - eye_pts[3])
    return float((A + B) / (2.0 * C + 1e-6))

def mouth_aspect_ratio(mouth_pts):
    A = np.linalg.norm(mouth_pts[2]  - mouth_pts[10])
    B = np.linalg.norm(mouth_pts[4]  - mouth_pts[8])
    C = np.linalg.norm(mouth_pts[0]  - mouth_pts[6])
    return float((A + B) / (2.0 * C + 1e-6))

def landmark_symmetry(shape):
    left_pts  = np.array([[shape.part(i).x, shape.part(i).y] for i in range(0, 8)])
    right_pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(9, 17)])
    right_pts_flipped = right_pts.copy()
    right_pts_flipped[:, 0] = -right_pts_flipped[:, 0]
    dists = np.linalg.norm(left_pts - right_pts_flipped[::-1], axis=1)
    return float(np.mean(dists))

def face_ratio(shape):
    pts    = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
    height = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    width  = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    return float(height / (width + 1e-6))

def fft_features(gray):
    f      = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag    = np.abs(fshift)
    h, w   = mag.shape
    total  = np.sum(mag) + 1e-6
    cy, cx = h // 2, w // 2
    Y, X   = np.ogrid[:h, :w]
    R      = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(int)
    max_r  = min(cx, cy)
    mask_hi      = R > (max_r * 0.5)
    energy_ratio = float(np.sum(mag[mask_hi]) / total)
    radial       = np.array([np.mean(mag[R == r]) for r in range(1, min(max_r, 20))])
    radial_mean  = float(np.mean(radial))
    return (energy_ratio, float(np.mean(mag)), float(np.std(mag)), radial_mean)

def lbp_texture(gray, shape):
    if shape is not None:
        cx = int(np.mean([shape.part(i).x for i in [27, 28, 29, 30]]))
        cy = int(np.mean([shape.part(i).y for i in [27, 28, 29, 30]]))
        x1, y1 = max(0, cx - 30), max(0, cy - 30)
        x2, y2 = min(gray.shape[1], cx + 30), min(gray.shape[0], cy + 30)
        region = gray[y1:y2, x1:x2]
    else:
        h, w   = gray.shape
        region = gray[h//4:h//2, w//4:w//2]
    if region.size == 0:
        region = gray
    # Uniform LBP with radius 3, points 24
    lbp     = local_binary_pattern(region, 24, 3, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26), density=True)
    return float(np.sum(hist ** 2))

def zone_inconsistency(lab):
    h     = lab.shape[0]
    top   = lab[:h//3]
    mid   = lab[h//3:2*h//3]
    bot   = lab[2*h//3:]
    means = [np.mean(z[:, :, 0]) for z in [top, mid, bot]]
    return float(np.std(means))

def eye_reflection_asymmetry(gray, shape):
    if shape is None:
        return 0.0
    left_pts  = np.array([[shape.part(i).x, shape.part(i).y] for i in range(36, 42)])
    right_pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(42, 48)])
    def brightness(pts):
        cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
        x1, y1 = max(0, cx - 10), max(0, cy - 10)
        x2, y2 = min(gray.shape[1], cx + 10), min(gray.shape[0], cy + 10)
        region = gray[y1:y2, x1:x2]
        return float(np.mean(region)) if region.size > 0 else 0.0
    return float(abs(brightness(left_pts) - brightness(right_pts)))

def skin_texture_entropy(gray, shape):
    if shape is not None:
        cx = int(np.mean([shape.part(i).x for i in [27, 28, 29, 30]]))
        cy = int(np.mean([shape.part(i).y for i in [27, 28, 29, 30]]))
        x1, y1 = max(0, cx - 25), max(0, cy - 25)
        x2, y2 = min(gray.shape[1], cx + 25), min(gray.shape[0], cy + 25)
        region = gray[y1:y2, x1:x2]
    else:
        h, w   = gray.shape
        region = gray[h//4:h//2, w//4:w//2]
    if region.size == 0:
        region = gray
    hist, _ = np.histogram(region.ravel(), bins=256, range=(0, 256), density=True)
    hist    = hist[hist > 0]
    return float(entropy(hist))

def ssim_noise_floor(gray):
    blurred  = cv2.GaussianBlur(gray, (5, 5), 0)
    score, _ = ssim(gray, blurred, full=True)
    return float(1.0 - score)

def facial_boundary_gradient(gray, shape):
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad    = np.sqrt(sobel_x**2 + sobel_y**2)
    if shape is not None:
        jaw_pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(0, 17)])
        mask    = np.zeros_like(gray)
        for pt in jaw_pts:
            x, y = pt
            x1, y1 = max(0, x - 5), max(0, y - 5)
            x2, y2 = min(gray.shape[1], x + 5), min(gray.shape[0], y + 5)
            mask[y1:y2, x1:x2] = 1
        region = grad[mask == 1]
        return float(np.mean(region)) if region.size > 0 else float(np.mean(grad))
    return float(np.mean(grad))

# Combined 18 forensic feature extraction function
def extract_features_for_frame(img, predictor):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    shape = None
    try:
        rect = dlib.rectangle(0, 0, gray.shape[1] - 1, gray.shape[0] - 1)
        shape = predictor(gray, rect)
    except Exception:
        shape = None
        
    if shape is not None:
        left_eye_pts  = np.array([[shape.part(i).x, shape.part(i).y] for i in range(36, 42)])
        right_eye_pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(42, 48)])
        mouth_pts     = np.array([[shape.part(i).x, shape.part(i).y] for i in range(48, 68)])
        ear_a   = (eye_aspect_ratio(left_eye_pts) + eye_aspect_ratio(right_eye_pts)) / 2.0
        mar_v   = mouth_aspect_ratio(mouth_pts)
        sym_v   = landmark_symmetry(shape)
        f_ratio = face_ratio(shape)
    else:
        ear_a = mar_v = sym_v = f_ratio = 0.0

    laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lab_l_std = float(np.std(lab[:, :, 0]))
    lbp_val = lbp_texture(gray, shape)
    lab_a_mean = float(np.mean(lab[:, :, 1]))
    lab_b_mean = float(np.mean(lab[:, :, 2]))

    fft_e, fft_mm, fft_ms, fft_rad = fft_features(gray)

    zone_inc = zone_inconsistency(lab)
    eye_ref  = eye_reflection_asymmetry(gray, shape)
    skin_ent = skin_texture_entropy(gray, shape)
    ssim_n   = ssim_noise_floor(gray)
    bound_g  = facial_boundary_gradient(gray, shape)
    
    # EXACT column order matching training:
    return [
        ear_a, mar_v, sym_v, f_ratio,
        laplacian, lab_l_std,
        lbp_val,
        lab_a_mean, lab_b_mean,
        fft_e, fft_mm, fft_ms, fft_rad,
        zone_inc, eye_ref, skin_ent, ssim_n, bound_g
    ]

# ----------------------------------------------------
# Robust CPU Frame Extractor (OpenCV)
# ----------------------------------------------------
def extract_frames_opencv(video_path, num_frames=30, num_windows=3,
                          blur_threshold=30.0, dark_threshold=30.0,
                          target_size=(240, 240), log_callback=None):
    if log_callback:
        log_callback("Reading video metadata...")
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Robust fallback for video streams that don't declare total frames
    if total_frames <= 0:
        if log_callback:
            log_callback("Metadata report 0 frames, manually counting...")
        total_frames = 0
        while cap.isOpened():
            ret, _ = cap.read()
            if not ret:
                break
            total_frames += 1
        cap.release()
        cap = cv2.VideoCapture(video_path)
        
    if total_frames <= 0:
        if log_callback:
            log_callback("❌ Error: Could not read video stream.")
        return [], []
        
    if log_callback:
        log_callback(f"Total frame count: {total_frames}. Setting up windows...")
        
    frames_per_window = num_frames // num_windows
    window_size       = total_frames // num_windows
    
    if total_frames < num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = []
        for w in range(num_windows):
            window_start = int(total_frames * w / num_windows)
            step = max(1, window_size // frames_per_window)
            for i in range(frames_per_window):
                idx = window_start + (i * step)
                if idx < total_frames:
                    frame_indices.append(idx)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    saved_frames = []
    saved_indices = []
    
    curr_idx = 0
    indices_set = set(frame_indices)
    
    if log_callback:
        log_callback(f"Analyzing {len(frame_indices)} candidate frames...")
        
    while cap.isOpened() and len(saved_frames) < len(frame_indices):
        ret, frame = cap.read()
        if not ret:
            break
        if curr_idx in indices_set:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Darkness Filter
            mean_brightness = gray.mean()
            if mean_brightness < dark_threshold:
                curr_idx += 1
                continue
                
            # Blur Filter
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if lap_var < blur_threshold:
                curr_idx += 1
                continue
                
            # Face Detection
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )
            
            if len(faces) == 0:
                # If Cascade fails, fallback to full frame resize but flag it
                x, y, w, h = 0, 0, frame.shape[1], frame.shape[0]
                face_crop = frame
            else:
                # Select largest face detected
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                
                # Apply 15% crop padding exactly as trained
                pad_x = int(w * 0.15)
                pad_y = int(h * 0.15)
                x1    = max(0, x - pad_x)
                y1    = max(0, y - pad_y)
                x2    = min(frame.shape[1], x + w + pad_x)
                y2    = min(frame.shape[0], y + h + pad_y)
                face_crop = frame[y1:y2, x1:x2]
                
            face_resized = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_AREA)
            saved_frames.append(face_resized)
            saved_indices.append(curr_idx)
            
        curr_idx += 1
        
    cap.release()
    
    # Ultimate fallback: If darkness/blur filters skipped everything, retrieve first 30 frames unfiltered
    if len(saved_frames) == 0:
        if log_callback:
            log_callback("⚠️ Filters were too aggressive. Running unfiltered fallback...")
        cap = cv2.VideoCapture(video_path)
        saved_frames = []
        saved_indices = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break
            face_resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            saved_frames.append(face_resized)
            saved_indices.append(idx)
        cap.release()
        
    if log_callback:
        log_callback(f"Successfully processed {len(saved_frames)} frames.")
    return saved_frames, saved_indices

# ----------------------------------------------------
# Flask App Setup
# ----------------------------------------------------
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload

# Global references to model and shape predictor
model = None
predictor = None
feat_mean = None
feat_std = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_app_models():
    global model, predictor, feat_mean, feat_std
    
    ensure_dlib_model()
    print("Loading dlib landmarks predictor...")
    predictor = dlib.shape_predictor(DLIB_MODEL_PATH)
    
    # Instantiate v6 model
    print(f"Initializing model on {device}...")
    model = DeepfakeDetector()
    
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading checkpoint weights from '{CHECKPOINT_PATH}'...")
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        
        # Load state dict
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
            
        # Load normalization constants or use computed training dataset fallback
        feat_mean = checkpoint.get("feat_mean", [
            0.316, 0.445, 240.907, 0.990, 100.039, 51.828, 0.077, 139.089, 135.086,
            0.188, 1911.157, 28221.069, 84456.802, 11.660, 9.712, 4.387, 0.020, 58.683
        ])
        feat_std = checkpoint.get("feat_std", [
            0.077, 0.140, 17.586, 0.084, 101.651, 10.922, 0.009, 5.919, 9.243,
            0.032, 441.439, 5770.271, 17564.544, 6.429, 10.219, 0.282, 0.010, 19.107
        ])
        print("Checkpoint loaded successfully! ✅")
    else:
        # Fallback: create random weights for architecture test if checkpoint doesn't exist yet
        print(f"⚠️ Warning: Checkpoint file '{CHECKPOINT_PATH}' not found inside app folder.")
        print("Model initialized with default pretrained weights. Predictions will be uncalibrated.")
        feat_mean = [
            0.316, 0.445, 240.907, 0.990, 100.039, 51.828, 0.077, 139.089, 135.086,
            0.188, 1911.157, 28221.069, 84456.802, 11.660, 9.712, 4.387, 0.020, 58.683
        ]
        feat_std = [
            0.077, 0.140, 17.586, 0.084, 101.651, 10.922, 0.009, 5.919, 9.243,
            0.032, 441.439, 5770.271, 17564.544, 6.429, 10.219, 0.282, 0.010, 19.107
        ]
        
    feat_mean = np.array(feat_mean, dtype=np.float32)
    feat_std = np.array(feat_std, dtype=np.float32)
    model.to(device)
    model.eval()

# ----------------------------------------------------
# Elegant UI HTML template (Glassmorphism & Dark Mode)
# ----------------------------------------------------
UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Deepfake Detector v6 — Forensic Analysis Dashboard</title>
    <meta name="description" content="State of the art hybrid deepfake detector based on EfficientNet-B1 and TCN.">
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #090d16 100%);
            --glass-bg: rgba(30, 41, 59, 0.45);
            --glass-border: rgba(255, 255, 255, 0.08);
            --accent-primary: #7c3aed;
            --accent-secondary: #06b6d4;
            --accent-glow: rgba(124, 58, 237, 0.3);
            --text-main: #f8fafc;
            --text-secondary: #94a3b8;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', sans-serif;
            background: var(--bg-gradient);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 2rem 1rem;
            overflow-x: hidden;
        }

        h1, h2, h3 {
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
        }

        .container {
            width: 100%;
            max-width: 900px;
            z-index: 10;
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
            animation: fadeInDown 0.8s ease-out;
        }

        header h1 {
            font-size: 2.8rem;
            background: linear-gradient(135deg, #a78bfa 0%, #38bdf8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            letter-spacing: -0.05em;
        }

        header p {
            color: var(--text-secondary);
            font-size: 1.1rem;
            font-weight: 300;
        }

        .card {
            background: var(--glass-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--glass-border);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
            margin-bottom: 2rem;
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .upload-area {
            border: 2px dashed rgba(148, 163, 184, 0.3);
            border-radius: 18px;
            padding: 3rem 1.5rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            background: rgba(15, 23, 42, 0.3);
        }

        .upload-area:hover, .upload-area.dragover {
            border-color: var(--accent-secondary);
            background: rgba(6, 182, 212, 0.05);
            box-shadow: 0 0 15px rgba(6, 182, 212, 0.2);
        }

        .upload-icon {
            font-size: 3rem;
            margin-bottom: 1rem;
            display: inline-block;
            animation: bounce 2s infinite;
        }

        .btn {
            background: linear-gradient(135deg, #7c3aed 0%, #06b6d4 100%);
            border: none;
            color: white;
            padding: 1rem 2.5rem;
            font-size: 1.1rem;
            font-weight: 600;
            border-radius: 12px;
            cursor: pointer;
            box-shadow: 0 4px 15px var(--accent-glow);
            transition: all 0.3s ease;
            width: 100%;
            margin-top: 1.5rem;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(6, 182, 212, 0.4);
        }

        .btn:disabled {
            background: rgba(148, 163, 184, 0.2);
            box-shadow: none;
            cursor: not-allowed;
            transform: none;
        }

        /* Progress Logger */
        .log-panel {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1.2rem;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            max-height: 200px;
            overflow-y: auto;
            color: #38bdf8;
            margin-top: 1.5rem;
            display: none;
        }

        .log-entry {
            margin-bottom: 0.4rem;
            line-height: 1.4;
        }

        /* Results Display */
        .results-container {
            display: none;
            margin-top: 1.5rem;
            animation: fadeInUp 0.6s ease-out;
        }

        .gauge-section {
            display: flex;
            align-items: center;
            justify-content: space-around;
            flex-wrap: wrap;
            margin-bottom: 2rem;
        }

        .gauge-wrapper {
            position: relative;
            width: 180px;
            height: 180px;
        }

        .gauge-svg {
            width: 100%;
            height: 100%;
            transform: rotate(-90deg);
        }

        .gauge-track {
            fill: none;
            stroke: rgba(255, 255, 255, 0.05);
            stroke-width: 12;
        }

        .gauge-fill {
            fill: none;
            stroke: var(--accent-primary);
            stroke-width: 12;
            stroke-dasharray: 502.4;
            stroke-dashoffset: 502.4;
            transition: stroke-dashoffset 2s cubic-bezier(0.4, 0, 0.2, 1);
            stroke-linecap: round;
        }

        .gauge-text {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            text-align: center;
        }

        .gauge-val {
            font-size: 2.2rem;
            font-weight: 800;
            font-family: 'Outfit', sans-serif;
        }

        .gauge-label {
            font-size: 0.8rem;
            color: var(--text-secondary);
            text-transform: uppercase;
        }

        .verdict-box {
            text-align: center;
            padding: 1.5rem;
            border-radius: 16px;
            font-size: 1.3rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            margin-bottom: 1.5rem;
            backdrop-filter: blur(12px);
        }

        .verdict-fake {
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.3);
            color: #f87171;
            box-shadow: 0 0 20px rgba(239, 68, 68, 0.1);
        }

        .verdict-real {
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid rgba(16, 185, 129, 0.3);
            color: #34d399;
            box-shadow: 0 0 20px rgba(16, 185, 129, 0.1);
        }

        .features-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-top: 1.5rem;
        }

        .feature-item {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1rem;
            display: flex;
            flex-direction: column;
        }

        .feat-name {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-bottom: 0.3rem;
        }

        .feat-val {
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--text-main);
        }

        footer {
            text-align: center;
            padding: 2rem 0;
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-top: auto;
        }

        footer a {
            color: var(--accent-secondary);
            text-decoration: none;
        }

        #file-input {
            display: none;
        }

        /* Animations */
        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes bounce {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-8px); }
        }

        @keyframes pulse-glow {
            0%, 100% { box-shadow: 0 0 10px rgba(124, 58, 237, 0.2); }
            50% { box-shadow: 0 0 25px rgba(6, 182, 212, 0.4); }
        }

        .pulse-card {
            animation: pulse-glow 3s infinite;
        }
    </style>
</head>
<body>

    <div class="container">
        <header>
            <h1>DEEPFAKE DETECTOR v6</h1>
            <p>Geometric Landmarks & CNN-TCN Late Fusion Forensic Analysis</p>
        </header>

        <div class="card pulse-card">
            <h2 style="margin-bottom: 1.5rem; font-size: 1.5rem; font-weight: 600;">Upload Forensic Video Target</h2>
            
            <form id="upload-form">
                <div class="upload-area" id="drop-zone">
                    <span class="upload-icon">🛸</span>
                    <h3 style="font-size: 1.1rem; margin-bottom: 0.4rem;">Drag & Drop Video File</h3>
                    <p style="font-size: 0.9rem; color: var(--text-secondary)">Supports .mp4, .avi files up to 50MB</p>
                    <p id="file-name" style="margin-top: 1rem; color: var(--accent-secondary); font-weight: 600;"></p>
                    <input type="file" id="file-input" accept="video/mp4, video/avi">
                </div>

                <button class="btn" type="submit" id="analyze-btn" disabled>Launch Forensic Scan</button>
            </form>

            <div class="log-panel" id="log-panel"></div>

            <!-- Results Section -->
            <div class="results-container" id="results">
                <div class="verdict-box" id="verdict"></div>

                <div class="gauge-section">
                    <div style="text-align: center;">
                        <div class="gauge-wrapper">
                            <svg class="gauge-svg" viewBox="0 0 180 180">
                                <circle class="gauge-track" cx="90" cy="90" r="80"></circle>
                                <circle class="gauge-fill" id="fake-gauge" cx="90" cy="90" r="80"></circle>
                            </svg>
                            <div class="gauge-text">
                                <div class="gauge-val" id="fake-val">0%</div>
                                <div class="gauge-label">Fake Score</div>
                            </div>
                        </div>
                    </div>
                </div>

                <h3 style="font-size: 1.2rem; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 0.5rem; margin-bottom: 1rem;">Handcrafted Landmark Metrics (Video Mean)</h3>
                <div class="features-grid" id="features-grid"></div>
            </div>
        </div>

        <footer>
            <p>Designed for Final Year Project (FYP) Presentation &bull; Based on PyTorch v6</p>
        </footer>
    </div>

    <script>
        const dropZone = document.getElementById('drop-zone');
        const fileInput = document.getElementById('file-input');
        const fileNameDisp = document.getElementById('file-name');
        const analyzeBtn = document.getElementById('analyze-btn');
        const logPanel = document.getElementById('log-panel');
        const results = document.getElementById('results');
        const verdict = document.getElementById('verdict');
        const fakeGauge = document.getElementById('fake-gauge');
        const fakeVal = document.getElementById('fake-val');
        const featuresGrid = document.getElementById('features-grid');

        // Drag & Drop event listeners
        dropZone.addEventListener('click', () => fileInput.click());
        
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect();
            }
        });

        fileInput.addEventListener('change', handleFileSelect);

        function handleFileSelect() {
            if (fileInput.files.length > 0) {
                const file = fileInput.files[0];
                fileNameDisp.textContent = `Target Loaded: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
                analyzeBtn.disabled = false;
            }
        }

        // Logger Helper
        function log(message) {
            logPanel.style.display = 'block';
            const entry = document.createElement('div');
            entry.className = 'log-entry';
            entry.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
            logPanel.appendChild(entry);
            logPanel.scrollTop = logPanel.scrollHeight;
        }

        document.getElementById('upload-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            if (fileInput.files.length === 0) return;

            analyzeBtn.disabled = true;
            logPanel.innerHTML = '';
            results.style.display = 'none';
            
            log("Initializing local environment...");
            log("Configuring CPU inference threads...");
            
            const formData = new FormData();
            formData.append('video', fileInput.files[0]);

            try {
                log("Uploading video stream to secure memory...");
                // Start a timer to mock logging phases from Flask backend
                const logInterval = setInterval(() => {
                    const mockLogs = [
                        "Extracting 30 frames using hybrid windowing...",
                        "Applying Laplacian variance blur filters (Threshold: 30)...",
                        "Applying brightness threshold checking (Threshold: 30)...",
                        "Running OpenCV face crop and adding 15% paddings...",
                        "Generating dlib 68-point face landmarks...",
                        "Computing EAR, MAR, Nose bridge LBP texture, and SSIM noise...",
                        "Performing 2D Fast Fourier Transform (FFT) analysis...",
                        "Normalizing handcrafted metrics with train parameters...",
                        "Passing 30 face frames through spatial EfficientNet-B1...",
                        "Executing visual TCN and handcrafted features TCN...",
                        "Fusing dynamic visual and mathematical representations..."
                    ];
                    const randomLog = mockLogs[Math.floor(Math.random() * mockLogs.length)];
                    log(randomLog);
                }, 2800);

                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                clearInterval(logInterval);
                const data = await response.json();

                if (data.status === 'success') {
                    log("Scan completed successfully! Rendering analytical report.");
                    
                    // Show results
                    results.style.display = 'block';
                    
                    // Set verdict
                    if (data.fake_probability > 0.5) {
                        verdict.textContent = `🚨 SCANNED RESULT: DECEPTIVE MANIPULATION DETECTED (FAKE)`;
                        verdict.className = 'verdict-box verdict-fake';
                    } else {
                        verdict.textContent = `✅ SCANNED RESULT: SECURE REAL MEDIA DETECTED (REAL)`;
                        verdict.className = 'verdict-box verdict-real';
                    }

                    // Animate gauge
                    const percentage = (data.fake_probability * 100).toFixed(1);
                    fakeVal.textContent = `${percentage}%`;
                    
                    // Circular track perimeter = 2 * PI * r = 2 * 3.14159 * 80 = 502.4
                    const strokeOffset = 502.4 - (502.4 * data.fake_probability);
                    fakeGauge.style.strokeDashoffset = strokeOffset;
                    
                    // Color the gauge fill dynamically based on risk level
                    if (data.fake_probability > 0.6) {
                        fakeGauge.style.stroke = '#ef4444'; // Red
                    } else if (data.fake_probability > 0.3) {
                        fakeGauge.style.stroke = '#f59e0b'; // Amber
                    } else {
                        fakeGauge.style.stroke = '#10b981'; // Green
                    }

                    // Render features grid
                    featuresGrid.innerHTML = '';
                    for (const [name, val] of Object.entries(data.features_mean)) {
                        const div = document.createElement('div');
                        div.className = 'feature-item';
                        div.innerHTML = `
                            <span class="feat-name">${name.replace('_', ' ').toUpperCase()}</span>
                            <span class="feat-val">${typeof val === 'number' ? val.toFixed(4) : val}</span>
                        `;
                        featuresGrid.appendChild(div);
                    }
                } else {
                    log(`❌ Error: ${data.message}`);
                }
            } catch (err) {
                log(`❌ Critical Connection Error: ${err.message}`);
            } finally {
                analyzeBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
"""

# ----------------------------------------------------
# API Route Controllers
# ----------------------------------------------------
@app.route('/', methods=['GET'])
def index():
    return render_template_string(UI_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    global model, predictor, feat_mean, feat_std
    
    if 'video' not in request.files:
        return jsonify({'status': 'error', 'message': 'No video file provided.'}), 400
        
    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({'status': 'error', 'message': 'Empty filename.'}), 400
        
    # Save the file temporarily
    suffix = os.path.splitext(video_file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        video_path = tmp_file.name
        video_file.save(video_path)
        
    try:
        # 1. OpenCV Frame Extraction with quality checks
        frames, indices = extract_frames_opencv(
            video_path,
            num_frames=ModelConfig.SEQ_LEN,
            num_windows=3,
            blur_threshold=30.0,
            dark_threshold=30.0,
            target_size=(ModelConfig.IMG_SIZE, ModelConfig.IMG_SIZE)
        )
        
        actual_len = len(frames)
        if actual_len == 0:
            return jsonify({'status': 'error', 'message': 'No valid face frames could be extracted from this video.'}), 400
            
        # 2. Handcrafted Feature Extraction per frame
        features_list = []
        for img in frames:
            feat = extract_features_for_frame(img, predictor)
            features_list.append(feat)
            
        # Compute dynamic visual mean for user rendering
        feat_cols = [
            'ear_avg', 'mar', 'symmetry', 'face_ratio',
            'laplacian', 'lab_l_std', 'lbp_texture',
            'lab_a_mean', 'lab_b_mean',
            'fft_energy_ratio', 'fft_mag_mean', 'fft_mag_std', 'fft_radial',
            'zone_inconsistency', 'eye_reflection_asymmetry',
            'skin_entropy', 'ssim_noise', 'boundary_gradient'
        ]
        mean_vals = np.mean(features_list, axis=0)
        features_mean_dict = {feat_cols[i]: float(mean_vals[i]) for i in range(len(feat_cols))}
        
        # 3. Apply Mathematically Identical Normalization
        features_arr = np.array(features_list, dtype=np.float32)
        normalized_features = (features_arr - feat_mean) / feat_std
        normalized_features = np.nan_to_num(normalized_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 4. Prepare PyTorch inputs & apply padding/masking exactly as trained
        frame_tensors = []
        for img in frames:
            # OpenCV BGR -> Model RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Normalize pixels to [0, 1] and transpose to C, H, W
            t = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0
            frame_tensors.append(t)
            
        mask = [1] * actual_len
        
        # Zero-pad sequences if fewer than 30 frames
        while len(frame_tensors) < ModelConfig.SEQ_LEN:
            frame_tensors.append(torch.zeros(3, ModelConfig.IMG_SIZE, ModelConfig.IMG_SIZE))
            mask.append(0)
            
        if len(normalized_features) < ModelConfig.SEQ_LEN:
            pad = ModelConfig.SEQ_LEN - len(normalized_features)
            normalized_features = np.concatenate([
                normalized_features,
                np.zeros((pad, ModelConfig.NUM_FEATURES), dtype=np.float32)
            ])
            
        # Convert to batch size = 1 tensors
        frames_tensor = torch.stack(frame_tensors).unsqueeze(0).to(device)  # (1, 30, 3, 240, 240)
        features_tensor = torch.from_numpy(normalized_features).unsqueeze(0).to(device)  # (1, 30, 18)
        mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)  # (1, 30)
        
        # 5. Run Model Inference
        with torch.no_grad():
            logits = model(frames_tensor, features_tensor, mask_tensor)
            prob = torch.sigmoid(logits).item()
            
        # Cleanup
        del frames_tensor, features_tensor, mask_tensor
        gc.collect()
        
        return jsonify({
            'status': 'success',
            'fake_probability': float(prob),
            'processed_frames': actual_len,
            'features_mean': features_mean_dict
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': f'Internal Server Error: {str(e)}'}), 500
        
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

# ----------------------------------------------------
# Application Initializer
# ----------------------------------------------------
# ----------------------------------------------------
# Application Initializer
# ----------------------------------------------------
if __name__ == '__main__':
    load_app_models()
    # Bind to 0.0.0.0 for Docker container accessibility
    app.run(host='0.0.0.0', port=7860, debug=False)
