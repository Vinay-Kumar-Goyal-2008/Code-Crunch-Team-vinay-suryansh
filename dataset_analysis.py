import os, numpy as np, random, sys
from PIL import Image

# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

BASE = 'c:/Users/sunil/OneDrive/Desktop/codecrunch'
SPLITS = {
    "TRAIN": BASE + '/Offroad_Segmentation_Training_Dataset/Offroad_Segmentation_Training_Dataset/train/Segmentation',
    "VAL"  : BASE + '/Offroad_Segmentation_Training_Dataset/Offroad_Segmentation_Training_Dataset/val/Segmentation',
    "TEST" : BASE + '/Offroad_Segmentation_testImages/Offroad_Segmentation_testImages/Segmentation',
}

CLASS_NAMES = {
    100: 'Trees', 200: 'Lush Bushes', 300: 'Dry Grass', 500: 'Dry Bushes',
    550: 'Gnd Clutter', 600: 'Flowers', 700: 'Logs', 800: 'Rocks',
    7100: 'Landscape', 10000: 'Sky'
}
CLS_IDS = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]

results = {}
for split_name, seg_dir in SPLITS.items():
    if not os.path.isdir(seg_dir):
        print(f"{split_name}: DIR NOT FOUND")
        continue
    files = sorted([f for f in os.listdir(seg_dir) if f.lower().endswith(('.png','.jpg'))])
    n = len(files)
    random.seed(42)
    sample = random.sample(files, min(150, n))
    pix = {k: 0 for k in CLS_IDS}
    imgs = {k: 0 for k in CLS_IDS}
    total = 0
    for fn in sample:
        m = np.array(Image.open(os.path.join(seg_dir, fn)), dtype=np.int32)
        total += m.size
        for k in CLS_IDS:
            c = int((m == k).sum())
            pix[k] += c
            if c > 0: imgs[k] += 1
    results[split_name] = {"n": n, "sample": len(sample), "pix": pix, "imgs": imgs, "total": total}

# ---- Table 1: Pixel % ----
print("\n=== PIXEL % DISTRIBUTION ACROSS ALL 3 SPLITS ===")
header = f"{'CLASS':<15}"
for s in ["TRAIN","VAL","TEST"]:
    if s in results:
        header += f"  {s}({results[s]['n']})%"
print(header)
print("-"*60)
for k in CLS_IDS:
    row = f"{CLASS_NAMES[k]:<15}"
    for s in ["TRAIN","VAL","TEST"]:
        if s not in results: continue
        r = results[s]
        pct = 100.0 * r["pix"][k] / r["total"] if r["total"] > 0 else 0
        row += f"  {pct:>9.2f}%"
    print(row)

# ---- Table 2: Images containing class ----
print("\n=== CLASS PRESENCE (images containing class / sample size) ===")
header2 = f"{'CLASS':<15}"
for s in ["TRAIN","VAL","TEST"]:
    if s in results:
        n = results[s]['sample']
        header2 += f"  {s}(/{ n})"
print(header2)
print("-"*60)
for k in CLS_IDS:
    row = f"{CLASS_NAMES[k]:<15}"
    for s in ["TRAIN","VAL","TEST"]:
        if s not in results: continue
        r = results[s]
        row += f"  {r['imgs'][k]:>4}/{r['sample']}"
    print(row)

# ---- Table 3: Shift ----
print("\n=== DISTRIBUTION SHIFT: TRAIN vs TEST ===")
if "TRAIN" in results and "TEST" in results:
    rt = results["TRAIN"]
    rx = results["TEST"]
    print(f"{'CLASS':<15}  {'Train%':>8}  {'Test%':>8}  {'Diff':>8}  Note")
    print("-"*65)
    for k in CLS_IDS:
        tp = 100.0 * rt["pix"][k] / rt["total"]
        xp = 100.0 * rx["pix"][k] / rx["total"]
        shift = xp - tp
        flag = " *** BIG SHIFT" if abs(shift) > 5 else (" * mild" if abs(shift) > 2 else "")
        print(f"{CLASS_NAMES[k]:<15}  {tp:>7.2f}%  {xp:>7.2f}%  {shift:>+7.2f}%  {flag}")
