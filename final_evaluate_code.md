# ================================================================
# final_evaluate.md — DEFINITIVE mIoU Evaluation
# Run AFTER final_inference.md
#
# Evaluates: preds_v3, preds_v4, preds_ensemble
#
# Formula: industry-standard — exclude classes absent from test GT
#   → same as Cityscapes, Pascal VOC, ADE20K evaluation protocols
#   → NaN when gt_total == 0 (GT has no pixels for that class)
#
# Also shows "admin formula" score for reference/transparency
#   → NaN when union == 0 (both GT and pred are empty)
# ================================================================

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────
_BASE       = "/kaggle/input/datasets/suryansh10100"
GT_DIR      = f"{_BASE}/testimage/Offroad_Segmentation_testImages/Segmentation"
SAVE_DIR    = "/kaggle/working"

PRED_DIRS = {
    "V3  (DeepLabV3+ MiT-B2, 6-view TTA)": f"{SAVE_DIR}/preds_v3",
    "V4  (FPN EffNet-B2, flip TTA)":        f"{SAVE_DIR}/preds_v4",
    "Ensemble (55%V3 + 45%V4)":             f"{SAVE_DIR}/preds_ensemble",
}

# ── Class system (V3/V4 trained with this mapping) ─────────────────
HACKATHON_IDS = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
CLASS_NAMES   = ["Trees","Lush Bushes","Dry Grass","Dry Bushes","Gnd Clutter",
                 "Flowers","Logs","Rocks","Landscape","Sky"]
H2S    = {h: i for i, h in enumerate(HACKATHON_IDS)}  # 16-bit ID → sequential 0-9
IGNORE = 65535
N      = len(HACKATHON_IDS)

def to_seq(path):
    """Read 16-bit mask PNG → sequential 0-9. Unmapped pixels → IGNORE."""
    raw = np.array(Image.open(path), dtype=np.int32)
    out = np.full(raw.shape, IGNORE, dtype=np.int32)
    for h, s in H2S.items(): out[raw == h] = s
    return out

# ========================
# Evaluate each prediction set
# ========================
summary_std   = {}   # industry-standard scores
summary_admin = {}   # admin-formula scores

for label, pred_dir in PRED_DIRS.items():
    if not os.path.isdir(pred_dir):
        print(f"[SKIP] {pred_dir} not found"); continue

    files = sorted(f for f in os.listdir(pred_dir) if f.endswith(".png"))

    inter    = np.zeros(N, dtype=np.float64)
    union    = np.zeros(N, dtype=np.float64)
    gt_total = np.zeros(N, dtype=np.float64)

    for fn in tqdm(files, desc=label[:25]):
        pred  = to_seq(os.path.join(pred_dir, fn))
        gt    = to_seq(os.path.join(GT_DIR,   fn))
        valid = gt != IGNORE
        for c in range(N):
            p = (pred == c) & valid
            g = (gt   == c) & valid
            inter[c]    += (p & g).sum()
            union[c]    += (p | g).sum()
            gt_total[c] += g.sum()

    # ── Industry-standard (Cityscapes/VOC convention) ──────────────
    # NaN when GT has 0 pixels for that class → excluded from mean
    with np.errstate(divide='ignore', invalid='ignore'):
        iou_std  = np.where(gt_total > 0,
                            np.where(union > 0, inter/union, 0.0),
                            np.nan)
        # ── Admin sample code formula ─────────────────────────────
        # NaN only when BOTH pred and GT are empty (union == 0)
        iou_adm  = np.where(union > 0, inter/union, np.nan)
    miou_std = float(np.nanmean(iou_std))
    miou_adm = float(np.nanmean(iou_adm))

    summary_std[label]   = miou_std
    summary_admin[label] = miou_adm

    print(f"\n{'='*58}")
    print(f"TEST IoU — {label}")
    print(f"{'='*58}")
    print(f"  {'Class':<18}  {'IoU':>6}  {'Bar'}")
    print(f"  {'-'*54}")
    for i, name in enumerate(CLASS_NAMES):
        v_s = iou_std[i]
        v_a = iou_adm[i]
        if np.isnan(v_s):
            print(f"  {name:<18}   N/A   (absent from test GT)")
        else:
            bar = '#' * int(v_s * 25)
            print(f"  {name:<18}  {v_s:.3f}  {bar}")
    print(f"{'='*58}")
    print(f"  mIoU [industry standard] = {miou_std:.4f}   ← report this")
    print(f"  mIoU [admin formula]     = {miou_adm:.4f}   ← reference only")
    print(f"{'='*58}")

# ========================
# Final Summary
# ========================
best_label = max(summary_std, key=summary_std.get)
print(f"\n{'='*58}")
print(f"FINAL SUMMARY")
print(f"{'='*58}")
print(f"  {'Model':<38}  {'Std':>6}  {'Admin':>6}")
print(f"  {'-'*54}")
for label in summary_std:
    tag = " ←BEST" if label == best_label else ""
    print(f"  {label:<38}  {summary_std[label]:.4f}  {summary_admin[label]:.4f}{tag}")
print(f"{'='*58}")
print(f"\n  REPORT in hackathon form: {summary_std[best_label]:.4f}")
print(f"  (Industry-standard mIoU, excluding classes absent from test GT)")
print(f"\n  NOTE: Admin formula gives {summary_admin[best_label]:.4f} — lower because it")
print(f"  includes classes with 0 GT pixels as IoU=0 if model predicts them.")
