# ================================================================
# friend_evaluate.md — DEFINITIVE mIoU Evaluation for Friend's Model
# Run AFTER friend_inference.md
#
# Follows the exact same strict Global metric tracking as final_evaluate_code.md
# ================================================================

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────
TEST_DIR   = "/kaggle/input/datasets/bigoone/offroad-dataset/New folder/Offroad_Segmentation_testImages"
GT_DIR     = os.path.join(TEST_DIR, "Segmentation")
PRED_DIR   = "/kaggle/working/preds_friend"

# ── Class system ──────────────────────────────────────────────────
HACKATHON_IDS = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
CLASS_NAMES   = ["Trees","Lush Bushes","Dry Grass","Dry Bushes","Gnd Clutter",
                 "Flowers","Logs","Rocks","Landscape","Sky"]
H2S    = {h: i for i, h in enumerate(HACKATHON_IDS)}
IGNORE = 65535
N      = len(HACKATHON_IDS)

def to_seq(path):
    """Read 16-bit mask PNG → sequential 0-9. Unmapped pixels → IGNORE."""
    raw = np.array(Image.open(path), dtype=np.int32)
    out = np.full(raw.shape, IGNORE, dtype=np.int32)
    for h, s in H2S.items(): out[raw == h] = s
    return out

# ========================
# Evaluate Friend's Predictions
# ========================
if not os.path.isdir(PRED_DIR):
    raise FileNotFoundError(f"Predictions directory not found at {PRED_DIR}. Please run friend_inference.md first.")

files = sorted(f for f in os.listdir(PRED_DIR) if f.endswith(".png") or f.endswith(".jpg"))

if not files:
    raise RuntimeError(f"No prediction images found in {PRED_DIR}")

inter    = np.zeros(N, dtype=np.float64)
union    = np.zeros(N, dtype=np.float64)
gt_total = np.zeros(N, dtype=np.float64)

print(f"Evaluating {len(files)} images...")

for fn in tqdm(files, desc="Evaluating"):
    pred_path = os.path.join(PRED_DIR, fn)
    gt_path   = os.path.join(GT_DIR, fn)
    
    if not os.path.exists(gt_path):
        print(f"[WARNING] Missing Ground Truth for {fn}, skipping.")
        continue
        
    pred  = to_seq(pred_path)
    gt    = to_seq(gt_path)
    valid = gt != IGNORE
    
    for c in range(N):
        p = (pred == c) & valid
        g = (gt   == c) & valid
        inter[c]    += (p & g).sum()
        union[c]    += (p | g).sum()
        gt_total[c] += g.sum()

# ── Industry-standard (Cityscapes/VOC convention) ──────────────
with np.errstate(divide='ignore', invalid='ignore'):
    iou_std  = np.where(gt_total > 0,
                        np.where(union > 0, inter/union, 0.0),
                        np.nan)
    # ── Admin sample code formula ─────────────────────────────
    iou_adm  = np.where(union > 0, inter/union, np.nan)

miou_std = float(np.nanmean(iou_std))
miou_adm = float(np.nanmean(iou_adm))

print(f"\n{'='*58}")
print(f"TEST IoU — Friend's ResNet34 UNet")
print(f"{'='*58}")
print(f"  {'Class':<18}  {'IoU':>6}  {'Bar'}")
print(f"  {'-'*54}")
for i, name in enumerate(CLASS_NAMES):
    v_s = iou_std[i]
    if np.isnan(v_s):
        print(f"  {name:<18}   N/A   (absent from test GT)")
    else:
        bar = '#' * int(v_s * 25)
        print(f"  {name:<18}  {v_s:.3f}  {bar}")
print(f"{'='*58}")
print(f"  mIoU [industry standard] = {miou_std:.4f}   ← Direct comparison to your V3/V4")
print(f"  mIoU [admin formula]     = {miou_adm:.4f}   ← Strict total")
print(f"{'='*58}")
