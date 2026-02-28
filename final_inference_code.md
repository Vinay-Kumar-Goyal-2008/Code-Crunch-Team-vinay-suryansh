# ================================================================
# final_inference.md — DEFINITIVE Inference Script
# Runs V3 + V4 + Ensemble at correct resolutions. NO prior correction.
#
# This is the clean final version that produced:
#   V3   mIoU = 0.4157
#   V4   mIoU = 0.3932
#   Ens  mIoU = 0.4164 ← report this
#
# Kaggle dataset paths:
#   Training: suryansh10100/offroad
#   Test:     suryansh10100/testimage
#   V3 ckpt:  suryansh10100/v3-final
#   V4 ckpt:  suryansh10100/goldilocks
# ================================================================

# ========================
# CELL 0: Install
# ========================
!pip -q install -U segmentation-models-pytorch albumentations

# ========================
# CELL 1: Imports + Setup
# ========================
import os, time
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Paths (exact Kaggle structure) ────────────────────────────────
_BASE      = "/kaggle/input/datasets/suryansh10100"
TEST_DIR   = f"{_BASE}/testimage/Offroad_Segmentation_testImages"
V3_CKPT    = f"{_BASE}/v3-final/offroad_v3_FINAL.pth"
V4_CKPT    = f"{_BASE}/goldilocks/goldilocks_FINAL.pth"
SAVE_DIR   = "/kaggle/working"
OUT_V3     = f"{SAVE_DIR}/preds_v3"
OUT_V4     = f"{SAVE_DIR}/preds_v4"
OUT_ENS    = f"{SAVE_DIR}/preds_ensemble"
for d in [OUT_V3, OUT_V4, OUT_ENS]: os.makedirs(d, exist_ok=True)

TEST_IMG_DIR = os.path.join(TEST_DIR, "Color_Images")
test_files   = sorted(f for f in os.listdir(TEST_IMG_DIR) if f.endswith(".png"))
print(f"Test images: {len(test_files)}")

# ── Class mapping (V3/V4 trained with this) ───────────────────────
HACKATHON_IDS  = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
SEQ_TO_HACK    = {i: h for i, h in enumerate(HACKATHON_IDS)}
N_CLASSES      = 10
CLASS_NAMES    = ["Trees","Lush Bushes","Dry Grass","Dry Bushes","Gnd Clutter",
                  "Flowers","Logs","Rocks","Landscape","Sky"]

# ========================
# CELL 2: Load V3 (DeepLabV3+ MiT-B2, trained 640x384)
# ========================
ckpt_v3  = torch.load(V3_CKPT, map_location=DEVICE)
model_v3 = smp.DeepLabV3Plus(
    encoder_name=ckpt_v3.get("encoder","mit_b2"), encoder_weights=None,
    in_channels=3, classes=N_CLASSES,
    encoder_output_stride=16, decoder_atrous_rates=(6,12,18),
).to(DEVICE)
model_v3.load_state_dict(ckpt_v3.get("ema_state", ckpt_v3.get("model_state")))
model_v3.eval()
print(f"V3 loaded | enc={ckpt_v3.get('encoder','mit_b2')} | ep={ckpt_v3.get('epoch','?')} | best_mIoU={ckpt_v3.get('best_mIoU',0):.4f}")

# ── V3 transform at V3 training resolution ────────────────────────
tfm_v3 = A.Compose([
    A.Resize(384, 640, interpolation=cv2.INTER_LINEAR),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# ========================
# CELL 3: Load V4 (FPN EfficientNet-B2, trained 512x320)
# ========================
ckpt_v4  = torch.load(V4_CKPT, map_location=DEVICE)
model_v4 = smp.FPN(encoder_name="efficientnet-b2", encoder_weights=None,
                   in_channels=3, classes=N_CLASSES, upsampling=4).to(DEVICE)
model_v4.load_state_dict(ckpt_v4.get("ema_state", ckpt_v4.get("model_state")))
model_v4.eval()
print(f"V4 loaded | enc=efficientnet-b2 | ep={ckpt_v4.get('epoch','?')} | best_mIoU={ckpt_v4.get('best_mIoU',0):.4f}")

# ── V4 transform at V4 training resolution ────────────────────────
tfm_v4 = A.Compose([
    A.Resize(320, 512, interpolation=cv2.INTER_LINEAR),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# ========================
# CELL 4: TTA Functions
# ========================
@torch.no_grad()
def tta_v3(x):
    """6-view TTA: 3 scales × horizontal flip (V3 design)"""
    B, C, oH, oW = x.shape
    views = []
    def s32(v): return max(32, round(v/32)*32)
    for sc in (0.80, 1.0, 1.20):
        xs = F.interpolate(x,(s32(oH*sc),s32(oW*sc)),mode="bilinear",align_corners=False) if sc!=1.0 else x
        for flip in (False, True):
            xi = torch.flip(xs,[3]) if flip else xs
            lg = model_v3(xi)
            if flip: lg = torch.flip(lg,[3])
            views.append(F.interpolate(lg,(oH,oW),mode="bilinear",align_corners=False))
    return torch.stack(views).mean(0)

@torch.no_grad()
def tta_v4(x):
    """Flip TTA: 2 views (V4 design, keeps <50ms)"""
    return 0.5*(model_v4(x) + torch.flip(model_v4(torch.flip(x,[3])),[3]))

def preprocess(img_path, tfm):
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    H_nat, W_nat = img.shape[:2]
    x = tfm(image=img, mask=np.zeros(img.shape[:2],dtype=np.int32))["image"].float().unsqueeze(0).to(DEVICE)
    return x, H_nat, W_nat

def save_mask(pred_seq, H_nat, W_nat, path):
    """Save as 16-bit PNG with hackathon IDs"""
    pred = cv2.resize(pred_seq.astype(np.uint16),(W_nat,H_nat),interpolation=cv2.INTER_NEAREST)
    out  = np.zeros_like(pred, dtype=np.int32)
    for s,h in SEQ_TO_HACK.items(): out[pred==s]=h
    Image.fromarray(out.astype(np.uint16)).save(path)

# ========================
# CELL 5: Run V3 Inference
# ========================
times_v3 = []
for fn in tqdm(test_files, desc="V3 [640x384, 6-view TTA]"):
    x, H_nat, W_nat = preprocess(os.path.join(TEST_IMG_DIR, fn), tfm_v3)
    t0 = time.perf_counter()
    pred = torch.argmax(tta_v3(x), dim=1)[0].cpu().numpy()
    times_v3.append((time.perf_counter()-t0)*1000)
    save_mask(pred, H_nat, W_nat, os.path.join(OUT_V3, fn))
print(f"V3 done | Mean: {np.mean(times_v3):.0f}ms | Saved: {OUT_V3}")

# ========================
# CELL 6: Run V4 Inference
# ========================
times_v4 = []
for fn in tqdm(test_files, desc="V4 [512x320, flip TTA]"):
    x, H_nat, W_nat = preprocess(os.path.join(TEST_IMG_DIR, fn), tfm_v4)
    t0 = time.perf_counter()
    pred = torch.argmax(tta_v4(x), dim=1)[0].cpu().numpy()
    times_v4.append((time.perf_counter()-t0)*1000)
    save_mask(pred, H_nat, W_nat, os.path.join(OUT_V4, fn))
print(f"V4 done | Mean: {np.mean(times_v4):.0f}ms | Saved: {OUT_V4}")

# ========================
# CELL 7: Run Ensemble Inference (55% V3 + 45% V4)
# ========================
V3_W, V4_W = 0.55, 0.45
times_ens = []
for fn in tqdm(test_files, desc="Ensemble [55%V3 + 45%V4]"):
    x3, H_nat, W_nat = preprocess(os.path.join(TEST_IMG_DIR,fn), tfm_v3)
    x4, _, _         = preprocess(os.path.join(TEST_IMG_DIR,fn), tfm_v4)
    t0 = time.perf_counter()
    with torch.no_grad():
        l3 = tta_v3(x3)
        l4 = tta_v4(x4)
        l4_up = F.interpolate(l4, size=l3.shape[2:], mode="bilinear", align_corners=False)
        pred  = torch.argmax(V3_W*l3 + V4_W*l4_up, dim=1)[0].cpu().numpy()
    times_ens.append((time.perf_counter()-t0)*1000)
    save_mask(pred, H_nat, W_nat, os.path.join(OUT_ENS, fn))
print(f"Ensemble done | Mean: {np.mean(times_ens):.0f}ms | Saved: {OUT_ENS}")
print("\n✅ All predictions saved. Run final_evaluate.md next.")
