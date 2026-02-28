# ============================================================
# OFFROAD SEGMENTATION — DEDICATED ATTEMPT C (DeepLabV3+)
# ============================================================

# -------------------------
# 0) Install (SAFE)
# -------------------------
!pip -q install -U segmentation-models-pytorch==0.3.3
!pip -q install albumentations opencv-python-headless

import subprocess, sys
try:
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "-U", "timm"])
    TIMM_OK = True
except Exception as e:
    print("timm install failed -> fallback to non-timm encoders.", e)
    TIMM_OK = False

import os, random, math
import numpy as np
from PIL import Image

import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp
from tqdm import tqdm

print("Torch:", torch.__version__)
print("SMP:", smp.__version__)
print("Albumentations:", A.__version__)
print("CUDA:", torch.cuda.is_available())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# -------------------------
# 1) Paths (KAGGLE)
# -------------------------
EXTRACT_PATH = "/kaggle/input"        # Kaggle auto-extracts uploaded datasets here
SAVE_DIR     = "/kaggle/working"      # Kaggle working directory for outputs
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Input : {EXTRACT_PATH}")
print(f"Output: {SAVE_DIR}")

# -------------------------
# 2) Auto-detect train/val roots
# -------------------------
def find_split_roots(base_dir):
    candidates = []
    for root, dirs, _ in os.walk(base_dir):
        dset = set(dirs)
        if "Color_Images" in dset and "Segmentation" in dset:
            candidates.append(root)

    train_root = None
    val_root = None

    for c in candidates:
        parts = [p.lower() for p in c.split(os.sep) if p]
        if train_root is None and "train" in parts:
            train_root = c
        if val_root is None and ("val" in parts or "valid" in parts or "validation" in parts):
            val_root = c

    return train_root, val_root, candidates

TRAIN_ROOT, VAL_ROOT, CANDS = find_split_roots(EXTRACT_PATH)

if TRAIN_ROOT is None or VAL_ROOT is None:
    raise RuntimeError("Could not auto-detect TRAIN_ROOT/VAL_ROOT.")

print("Detected TRAIN_ROOT:", TRAIN_ROOT)
print("Detected VAL_ROOT:", VAL_ROOT)

# -------------------------
# 3) Config (Tesla T4 friendly)
# -------------------------
W, H = 480, 288
N_CLASSES = 10
IGNORE = 255

# ONLY ATTEMPT C IS RUN
TOTAL_EPOCHS = 30        

NUM_WORKERS = 2
PIN_MEMORY = True

BATCH_C = 4
LR_C = 6e-4
WEIGHT_DECAY = 1e-4

ACCUM_C = 2  

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

set_seed(42)

# -------------------------
# 4) Label mapping
# -------------------------
HACKATHON_IDS_TO_TRAIN_IDS = {
    100: 0, 200: 1, 300: 2, 500: 3, 550: 4,
    600: 5, 700: 6, 800: 7, 7100: 8, 10000: 9
}

CLASS_NAMES = ["Trees","Lush Bushes","Dry Grass","Dry Bushes","Gnd Clutter",
               "Flowers","Logs","Rocks","Landscape","Sky"]

def convert_mask_np(mask_np: np.ndarray) -> np.ndarray:
    out = np.full(mask_np.shape, IGNORE, dtype=np.int64)
    for hid, tid in HACKATHON_IDS_TO_TRAIN_IDS.items():
        out[mask_np == hid] = tid
    return out

# -------------------------
# 5) Albumentations helpers
# -------------------------
def AResize(h, w):
    try: return A.Resize(h, w, interpolation=cv2.INTER_LINEAR)
    except TypeError: return A.Resize(h, w)

def maybe(transform_cls_name, *args, **kwargs):
    t = getattr(A, transform_cls_name, None)
    if t is None: return None
    try: return t(*args, **kwargs)
    except TypeError: return None

def make_tf(kind="val"):
    norm = A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
    if kind == "train_strong": # Attempt C uses Strong
        tlist = [
            AResize(H, W), A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.6),
            A.RandomBrightnessContrast(p=0.55), A.HueSaturationValue(p=0.35),
            maybe("RandomGamma", p=0.25), maybe("CLAHE", p=0.15),
            maybe("GaussNoise", var_limit=(10.0, 60.0), p=0.25),
            maybe("MotionBlur", blur_limit=(3, 7), p=0.12),
            maybe("GaussianBlur", blur_limit=(3, 7), p=0.12),
            maybe("CoarseDropout", max_holes=10, max_height=28, max_width=28, p=0.25),
            norm, ToTensorV2()
        ]
        return A.Compose([t for t in tlist if t is not None], additional_targets={"mask": "mask"})
    return A.Compose([AResize(H, W), norm, ToTensorV2()], additional_targets={"mask": "mask"})

# -------------------------
# 6) Dataset
# -------------------------
class OffroadDataset(Dataset):
    def __init__(self, root, tfm):
        self.img_dir  = os.path.join(root, "Color_Images")
        self.mask_dir = os.path.join(root, "Segmentation")
        self.tfm = tfm
        self.ids = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        name = self.ids[idx]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask = convert_mask_np(np.array(Image.open(os.path.join(self.mask_dir, name)), dtype=np.int32))
        out = self.tfm(image=img, mask=mask)
        m = out["mask"]
        if isinstance(m, torch.Tensor): m = m.cpu().numpy()
        m = np.where((m >= 0) & (m < N_CLASSES), m, IGNORE)
        return out["image"].float(), torch.from_numpy(m).long(), name

def make_loaders():
    train_ds = OffroadDataset(TRAIN_ROOT, make_tf("train_strong"))
    val_ds   = OffroadDataset(VAL_ROOT, make_tf("val"))
    train_loader = DataLoader(train_ds, batch_size=BATCH_C, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_C, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return train_loader, val_loader

# -------------------------
# 7) Metrics (TRUE GLOBAL MIOU)
# -------------------------
@torch.no_grad()
def compute_inter_union(logits, y, num_classes=N_CLASSES, ignore_index=IGNORE):
    pred = torch.argmax(logits, dim=1)
    valid = (y != ignore_index)
    inter = torch.zeros(num_classes, device=logits.device)
    union = torch.zeros(num_classes, device=logits.device)
    for c in range(num_classes):
        pc = (pred == c) & valid
        tc = (y == c) & valid
        inter[c] = (pc & tc).sum()
        union[c] = (pc | tc).sum()
    return inter, union

# -------------------------
# 8) EMA + TTA
# -------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.backup = None
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            v = v.detach()
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v, alpha=(1.0 - self.decay))
            else:
                self.shadow[k].copy_(v)
    def store_and_apply(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
    def restore(self, model):
        model.load_state_dict(self.backup, strict=True)
        self.backup = None

@torch.no_grad()
def tta_logits(model, x):
    l1 = model(x)
    l2 = torch.flip(model(torch.flip(x, dims=[3])), dims=[3])
    return 0.5 * (l1 + l2)

# -------------------------
# 9) Model/loss builders
# -------------------------
def build_model():
    enc = "timm-efficientnet-b4" if TIMM_OK else "resnet50"
    print(f"[Attempt C] Encoder: {enc}")
    return smp.DeepLabV3Plus(encoder_name=enc, encoder_weights="imagenet", in_channels=3, classes=N_CLASSES).to(DEVICE)

def build_loss():
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", classes=list(range(N_CLASSES)), ignore_index=IGNORE)
    lovasz = smp.losses.LovaszLoss(mode="multiclass", ignore_index=IGNORE)
    def loss_c(logits, y):
        return 0.50 * ce(logits, y) + 0.30 * dice(logits, y) + 0.20 * lovasz(F.softmax(logits, dim=1), y)
    return loss_c

# -------------------------
# 10) Dedicated Train Loop
# -------------------------
def run_attempt_c(epochs):
    print(f"\n{'='*70}\nAttempt C (DeepLabV3+) Dedicated Training starting... (epochs={epochs})\n{'='*70}")
    set_seed(42)
    model = build_model()
    loss_fn = build_loss()
    train_loader, val_loader = make_loaders()

    optimizer = optim.AdamW(model.parameters(), lr=LR_C, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)))
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    ema = EMA(model, decay=0.999) 
    accum_steps = ACCUM_C

    best_miou = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss = 0.0
        pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"Attempt C [train] Ep {epoch}/{epochs}")
        
        for i, (x, y, _) in pbar:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                loss = loss_fn(model(x), y) / accum_steps
            scaler.scale(loss).backward()
            if (i % accum_steps) == 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            tr_loss += loss.item() * accum_steps
            scheduler.step()
            pbar.set_postfix(loss=tr_loss / i, lr=optimizer.param_groups[0]["lr"])

        # TRUE GLOBAL EVALUATION
        model.eval()
        ema.store_and_apply(model)
        
        va_loss = 0.0
        tot_inter = torch.zeros(N_CLASSES, device=DEVICE)
        tot_union = torch.zeros(N_CLASSES, device=DEVICE)

        with torch.no_grad():
            for x, y, _ in tqdm(val_loader, desc=f"Attempt C [val]   Ep {epoch}/{epochs}"):
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                logits = tta_logits(model, x) # Attempt C utilizes TTA natively
                va_loss += loss_fn(logits, y).item()
                inter, union = compute_inter_union(logits, y)
                tot_inter += inter
                tot_union += union

        va_loss /= len(val_loader)
        
        # Calculate Global mIoU across all validation samples
        ious = []
        ious_per_class = {}
        admin_sum = 0.0
        
        for c in range(N_CLASSES):
            if tot_union[c] > 0:
                iou_val = (tot_inter[c] / tot_union[c]).item()
                ious.append(iou_val)
                ious_per_class[c] = iou_val
                admin_sum += iou_val
            else:
                ious_per_class[c] = np.nan
                # If ground truth was completely missing, but model predicted it anyway (union > 0),
                # it would have been caught above. If union == 0, true admin score adds 0.
        
        va_miou = float(np.mean(ious)) if ious else 0.0
        admin_miou = admin_sum / N_CLASSES

        ema.restore(model)
        print(f"\nAttempt C Ep {epoch:02d}: TrainLoss={tr_loss/len(train_loader):.4f} | ValLoss={va_loss:.4f}")
        for c in range(N_CLASSES):
            iou_val = ious_per_class[c]
            if np.isnan(iou_val):
                print(f"  {CLASS_NAMES[c]:>15}: N/A (absent)")
            else:
                bar = '#' * int(iou_val * 20)
                print(f"  {CLASS_NAMES[c]:>15}: {iou_val:.3f}  {bar}")
        print("="*50)
        print(f"  mIoU [industry standard] = {va_miou:.4f}")
        print(f"  mIoU [admin formula]     = {admin_miou:.4f}")
        print("="*50)

        if va_miou > best_miou:
            best_miou = va_miou
            best_state = {"attempt": "C", "epoch": epoch, "best_mIoU": best_miou, "model_state": model.state_dict(), "ema_state": ema.shadow}
            
            save_name = "attempt_C_best.pth"
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, save_name))
            torch.save(best_state, os.path.join(SAVE_DIR, "offroad_best_attempt_C.pth"))
            print(f"  --> Saved new absolute best: {save_name} (mIoU: {best_miou:.4f})")

    return best_state

if __name__ == "__main__":
    best_c = run_attempt_c(TOTAL_EPOCHS)
    print(f"\n{'='*70}\nTRAINING COMPLETED: Attempt C achieved mIoU= {best_c['best_mIoU']:.4f} at epoch= {best_c['epoch']}\n{'='*70}")
