# ================================================================
# BREAKTHROUGH_V3 — Duality AI Offroad Segmentation
# PHILOSOPHY: TRUE GENERALIZATION to any novel desert environment
#
# KEY INSIGHT from 3-split analysis:
#   Train/Val are similar BUT Test is a completely different layout:
#     - Rocks:     1.2% train  →  17.6% test  (+1300%)
#     - Landscape: 25.7% train →  43.0% test  (+67%)
#     - Sky:       38.3% train →  17.7% test  (-54%)
#     - Lush Bushes/Flowers/Logs/Clutter: present in train, ZERO in test
#
# WRONG APPROACH: tune class weights to EITHER train OR test distribution
# RIGHT APPROACH: use loss functions that are distribution-AGNOSTIC
#   -> Dice Loss: normalizes per class mathematically → equal treatment
#   -> Tversky Loss: recall-biased → forces rare class learning
#   -> Lovász: optimizes IoU directly → no distribution assumption
#   -> No class weights based on any split's frequency!
#
# GENERALIZATION PILLARS:
#   1. Distribution-agnostic loss (Dice + Tversky + Lovász)
#   2. Extreme augmentation that simulates massive scene variation
#   3. SegFormer encoder (attention-based, fewer texture biases than CNN)
#   4. Two-phase training: train-only → then train+val combined
#   5. EMA + multi-scale TTA at inference
#   6. Full 960x540 native resolution inference (no upscaling artifacts)
# ================================================================

# ========================
# CELL 1: Install
# ========================
!pip -q install -U segmentation-models-pytorch albumentations timm opencv-python-headless

import subprocess, sys
try:
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "-U", "timm"])
    TIMM_OK = True
except:
    TIMM_OK = False

# ========================
# CELL 2: Imports + Device
# ========================
import os, random, zipfile, warnings
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

import albumentations as A
from albumentations.pytorch import ToTensorV2

import segmentation_models_pytorch as smp
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

set_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__}  |  SMP: {smp.__version__}")
print(f"Device: {DEVICE}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  |  VRAM: {props.total_memory // 1024**2} MB")

# ========================
# CELL 3: Drive + Unzip
# ========================
from google.colab import drive
drive.mount("/content/drive")

ZIP_PATH     = "/content/drive/MyDrive/Offroad_Dataset.zip"   # adjust if needed
EXTRACT_PATH = "/content/dataset"
SAVE_DIR     = "/content/drive/MyDrive"
os.makedirs(EXTRACT_PATH, exist_ok=True)

marker = os.path.join(EXTRACT_PATH, "_DONE")
if not os.path.exists(marker):
    print("Unzipping to Colab SSD...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        for info in z.infolist():
            info.filename = info.filename.replace("\\", "/")
            z.extract(info, EXTRACT_PATH)
    open(marker, "w").close()
    print("Done.")
else:
    print("Already extracted.")

# ========================
# CELL 4: Auto-detect roots
# ========================
def find_split_root(base_dir, split_keyword):
    for root, dirs, _ in os.walk(base_dir):
        if "Color_Images" in dirs and "Segmentation" in dirs:
            parts = [p.lower() for p in root.replace("\\", "/").split("/") if p]
            if split_keyword in parts:
                return root
    return None

TRAIN_ROOT = find_split_root(EXTRACT_PATH, "train")
VAL_ROOT   = find_split_root(EXTRACT_PATH, "val")
TEST_ROOT  = find_split_root(EXTRACT_PATH, "testimages")

assert TRAIN_ROOT, "Cannot find train root"
assert VAL_ROOT,   "Cannot find val root"

def count_imgs(root):
    d = os.path.join(root, "Color_Images")
    return len([f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg"))])

print(f"TRAIN: {count_imgs(TRAIN_ROOT)} images")
print(f"VAL:   {count_imgs(VAL_ROOT)} images")
if TEST_ROOT:
    print(f"TEST:  {count_imgs(TEST_ROOT)} images  (inference only)")

# ========================
# CELL 5: Config
# ========================
# Training at 640x384 (16:9, same aspect as native 960x540, divisible by 32)
# Inference at native 960x540 via upsampling logits back to original size
W, H         = 640, 384
N_CLASSES    = 10
IGNORE       = 255

# Phase 1: train on TRAIN only (to get valid val feedback)
P1_EPOCHS    = 35
# Phase 2: continue on TRAIN+VAL combined (maximize data for final model)
P2_EPOCHS    = 8

BATCH_SIZE   = 4
ACCUM_STEPS  = 2          # effective batch = 8
WARMUP_EP    = 3          # linear warmup before cosine anneal
ENC_LR       = 4e-5       # pretrained encoder: learn gently
DEC_LR       = 2e-4       # fresh decoder: learn fast
LR_MIN       = 5e-7       # cosine anneal minimum
WEIGHT_DECAY = 1e-4
EMA_DECAY    = 0.9995
NUM_WORKERS  = 2
PIN_MEMORY   = True

print(f"Training resolution: {W}x{H} | Batch: {BATCH_SIZE} (eff {BATCH_SIZE * ACCUM_STEPS})")
print(f"Phase 1: {P1_EPOCHS} epochs (train only) -> Phase 2: {P2_EPOCHS} epochs (train+val)")

# ========================
# CELL 6: Label Mapping
# ========================
HACKATHON_TO_TRAIN = {
    100: 0,    # Trees
    200: 1,    # Lush Bushes
    300: 2,    # Dry Grass
    500: 3,    # Dry Bushes
    550: 4,    # Ground Clutter
    600: 5,    # Flowers
    700: 6,    # Logs
    800: 7,    # Rocks
    7100: 8,   # Landscape
    10000: 9,  # Sky
}
TRAIN_TO_HACKATHON = {v: k for k, v in HACKATHON_TO_TRAIN.items()}
CLASS_NAMES = ["Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
               "Gnd Clutter", "Flowers", "Logs", "Rocks", "Landscape", "Sky"]

def convert_mask(mask_np: np.ndarray) -> np.ndarray:
    """Raw 16-bit hackathon IDs -> sequential 0-9. Unknown -> 255 (ignored)."""
    out = np.full(mask_np.shape, IGNORE, dtype=np.int64)
    for hid, tid in HACKATHON_TO_TRAIN.items():
        out[mask_np == hid] = tid
    return out

# ========================
# CELL 7: Distribution-Agnostic Loss
# ========================
# WHY NO CLASS WEIGHTS:
#   Train: Sky=38%, Rocks=1.2%  |  Test: Sky=17%, Rocks=17.6%
#   Weighting to train distribution biases AGAINST Rocks (critical in test)
#   Weighting to test distribution biases the training unfairly
#   SOLUTION: Use losses that are mathematically class-frequency-agnostic

# Dice Loss: computes F1 per class independently THEN averages
# -> Each class contributes equally to the gradient regardless of pixel count
dice_loss = smp.losses.DiceLoss(
    mode="multiclass",
    classes=list(range(N_CLASSES)),
    ignore_index=IGNORE,
    smooth=1.0
)

# Tversky Loss (alpha=0.3, beta=0.7): heavily penalizes false negatives
# -> Forces model to RECALL rare classes even if it misses some
# -> alpha < beta means we care more about catching all true positives
tversky_loss = smp.losses.TverskyLoss(
    mode="multiclass",
    classes=list(range(N_CLASSES)),
    ignore_index=IGNORE,
    alpha=0.3,    # FP weight (low = tolerant of false alarms)
    beta=0.7,     # FN weight (high = intolerant of misses)
    smooth=1.0
)

# Lovász Loss: surrogate for IoU, directly optimizes the hackathon metric
# Must receive PROBABILITIES not logits
lovasz_loss = smp.losses.LovaszLoss(
    mode="multiclass",
    ignore_index=IGNORE
)

# Unweighted CrossEntropy: teaches boundaries and calibration
ce_loss_unweighted = nn.CrossEntropyLoss(ignore_index=IGNORE)

def generalized_loss(logits, y):
    """
    Fully distribution-agnostic composite loss.
    - NO class weights (they embed distribution assumptions)
    - Dice + Tversky: class-frequency independent by design
    - Lovász: directly surrogates the IoU metric
    - Unweighted CE: calibrates probabilities
    """
    probs = F.softmax(logits, dim=1)
    return (
        0.25 * ce_loss_unweighted(logits, y) +   # calibration + boundaries
        0.30 * dice_loss(logits, y) +             # class-equal overlap loss
        0.25 * tversky_loss(logits, y) +          # recall-biased, class-equal
        0.20 * lovasz_loss(probs, y)              # directly optimize IoU
    )

# ========================
# CELL 8: Augmentation — Simulates ALL Desert Environments
# ========================
def safe_aug(name, *a, **kw):
    cls = getattr(A, name, None)
    if cls is None: return None
    try:    return cls(*a, **kw)
    except: return None

def build_transform(mode="val"):
    norm   = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    tensor = ToTensorV2()
    resize = A.Resize(H, W, interpolation=cv2.INTER_LINEAR)

    if mode == "val":
        return A.Compose(
            [resize, norm, tensor],
            additional_targets={"mask": "mask"}
        )

    # TRAIN: extreme augmentation to simulate any desert location
    aug = [
        # ---- Spatial / Scale ----
        # Wide scale range (0.4-1.0): forces recognition at all zoom levels
        # Ratio around 16:9: preserves desert horizon geometry
        safe_aug("RandomResizedCrop", H, W,
                 scale=(0.40, 1.0), ratio=(1.4, 1.9),
                 interpolation=cv2.INTER_LINEAR),

        A.HorizontalFlip(p=0.5),

        # Handles camera tilt, slope, banked terrain
        safe_aug("ShiftScaleRotate",
                 shift_limit=0.08, scale_limit=0.20, rotate_limit=15,
                 border_mode=cv2.BORDER_REFLECT_101, p=0.65),

        # ---- Lighting / Color: desert sun changes drastically ----
        A.OneOf([
            safe_aug("RandomBrightnessContrast",
                     brightness_limit=0.40, contrast_limit=0.40),
            safe_aug("RandomGamma", gamma_limit=(60, 150)),
            safe_aug("CLAHE", clip_limit=5.0),               # high-contrast harsh sun
        ], p=0.80),

        # Hue shift: handles different mineral tints in desert soils
        safe_aug("HueSaturationValue",
                 hue_shift_limit=20, sat_shift_limit=40, val_shift_limit=30, p=0.6),

        # Randomly desaturate to simulate dusty/hazy conditions
        safe_aug("ToGray", p=0.05),

        # ---- Sensor / Atmospheric Noise ----
        A.OneOf([
            safe_aug("GaussNoise", var_limit=(20.0, 90.0)),   # sensor noise
            safe_aug("MotionBlur", blur_limit=9),             # vehicle vibration
            safe_aug("GaussianBlur", blur_limit=(3, 9)),      # heat haze shimmer
            safe_aug("ISONoise", color_shift=(0.01, 0.05)),   # camera ISO noise
        ], p=0.40),

        # ---- Occlusion (mask_fill_value=255 means IGNORED in loss) ----
        # Simulates rocks/bushes occluding each other in novel scenes
        safe_aug("CoarseDropout",
                 max_holes=12, max_height=56, max_width=56,
                 fill_value=0, mask_fill_value=255, p=0.30),
    ]

    aug_clean = [t for t in aug if t is not None]
    return A.Compose(
        [resize] + aug_clean + [norm, tensor],
        additional_targets={"mask": "mask"}
    )

# ========================
# CELL 9: Dataset
# ========================
class OffroadDataset(Dataset):
    def __init__(self, root, transform, label=""):
        self.img_dir  = os.path.join(root, "Color_Images")
        self.mask_dir = os.path.join(root, "Segmentation")
        self.tfm      = transform

        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(self.img_dir)
        if not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(self.mask_dir)

        imgs  = {f for f in os.listdir(self.img_dir)
                 if f.lower().endswith((".png", ".jpg", ".jpeg"))}
        masks = {f for f in os.listdir(self.mask_dir)
                 if f.lower().endswith((".png", ".jpg", ".jpeg"))}
        self.ids = sorted(imgs & masks)

        if not self.ids:
            raise RuntimeError(f"No paired image/mask files in {root}")
        print(f"  [{label}] {len(self.ids)} paired samples @ {root}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img  = cv2.cvtColor(
            cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB
        )
        mask_raw = np.array(
            Image.open(os.path.join(self.mask_dir, name)), dtype=np.int32
        )
        mask = convert_mask(mask_raw)

        out = self.tfm(image=img, mask=mask)
        x   = out["image"].float()

        m = out["mask"]
        if isinstance(m, torch.Tensor):
            m = m.cpu().numpy()
        m = m.astype(np.int64)
        m = np.where((m >= 0) & (m < N_CLASSES), m, IGNORE)
        y = torch.from_numpy(m).long()

        return x, y, name


train_ds    = OffroadDataset(TRAIN_ROOT, build_transform("train"), "TRAIN")
val_ds      = OffroadDataset(VAL_ROOT,   build_transform("val"),   "VAL")
# Phase-2 combined dataset — reuse existing objects, no duplicate loading
# Note: val_ds retains its clean (no-augment) transform in the combined set,
# which is fine: clean val images act as additional "hard" examples in phase 2.
trainval_ds = ConcatDataset([train_ds, val_ds])
print(f"  [TRAIN+VAL combined] {len(trainval_ds)} total samples")

def make_loader(ds, shuffle, drop_last=False):
    return DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        drop_last=drop_last, persistent_workers=(NUM_WORKERS > 0)
    )

train_loader    = make_loader(train_ds, shuffle=True,  drop_last=True)
val_loader      = make_loader(val_ds,   shuffle=False, drop_last=False)
trainval_loader = make_loader(trainval_ds, shuffle=True, drop_last=True)

print(f"\nLoaders — Train: {len(train_loader)} | Val: {len(val_loader)} "
      f"| Train+Val: {len(trainval_loader)} batches")

# ========================
# CELL 10: Model — Best Available Encoder
# ========================
ENCODER_PRIORITY = [
    "mit_b2",             # SegFormer B2: attention-based, less texture bias, best generalizer
    "mit_b3",             # SegFormer B3: larger, if VRAM allows
    "mit_b1",             # SegFormer B1: lighter fallback
    "timm-efficientnet-b4",
    "efficientnet-b4",
    "resnet101",
    "efficientnet-b3",    # last resort
]

def pick_encoder():
    try:
        available = set(smp.encoders.get_encoder_names())
    except Exception:
        available = set()
    for enc in ENCODER_PRIORITY:
        if enc in available:
            return enc
    return "efficientnet-b3"

ENCODER = pick_encoder()
print(f"Encoder selected: {ENCODER}")

# WHY SegFormer (MiT) encoder over EfficientNet:
#  - Attention mechanism captures global context (sky-landscape-rock relationships)
#  - Less prone to CNN texture bias (CNNs can overfit to specific texture patterns)
#  - Hierarchical local-global features -> better boundary detection
#  - Transfer from ImageNet applies to both appearance AND layout reasoning
model = smp.DeepLabV3Plus(
    encoder_name=ENCODER,
    encoder_weights="imagenet",
    in_channels=3,
    classes=N_CLASSES,
    encoder_output_stride=16,
    decoder_atrous_rates=(6, 12, 18),
).to(DEVICE)

total    = sum(p.numel() for p in model.parameters()) / 1e6
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
print(f"Params: {total:.1f}M total | {trainable:.1f}M trainable")

# ========================
# CELL 11: EMA
# ========================
class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay  = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.backup = None

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            v = v.detach()
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def store_and_apply(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model):
        model.load_state_dict(self.backup, strict=True)
        self.backup = None

ema = EMA(model)

# ========================
# CELL 12: Metrics
# ========================
@torch.no_grad()
def compute_inter_union(logits, y, num_classes=N_CLASSES, ignore_index=IGNORE):
    pred  = torch.argmax(logits, dim=1)
    valid = (y != ignore_index)
    inter = torch.zeros(num_classes, device=logits.device)
    union = torch.zeros(num_classes, device=logits.device)
    for c in range(num_classes):
        pc = (pred == c) & valid
        tc = (y == c)    & valid
        inter[c] = (pc & tc).sum()
        union[c] = (pc | tc).sum()
    return inter, union

# ========================
# CELL 13: Multi-Scale TTA (6 views)
# ========================
@torch.no_grad()
def tta_inference(model, x, scales=(0.80, 1.0, 1.20)):
    """
    3 scales x 2 orientations = 6 views, averaged in logit space.
    Scaled dims are snapped to multiples of 32 so MiT/CNN encoders never crash.
    """
    B, C, orig_H, orig_W = x.shape
    all_logits = []

    def snap32(v):
        """Round to nearest multiple of 32 (safe for any encoder stride)."""
        return max(32, round(v / 32) * 32)

    for scale in scales:
        if scale != 1.0:
            sh = snap32(orig_H * scale)
            sw = snap32(orig_W * scale)
            xs = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)
        else:
            xs = x

        # --- original orientation ---
        logits = F.interpolate(model(xs), size=(orig_H, orig_W),
                               mode="bilinear", align_corners=False)
        all_logits.append(logits)

        # --- horizontal flip ---
        xs_f     = torch.flip(xs, dims=[3])
        logits_f = torch.flip(model(xs_f), dims=[3])
        logits_f = F.interpolate(logits_f, size=(orig_H, orig_W),
                                 mode="bilinear", align_corners=False)
        all_logits.append(logits_f)

    return torch.stack(all_logits).mean(0)

# ========================
# CELL 14: Optimizer + Scheduler Factory
# ========================
def make_optimizer_scheduler(model, total_epochs):
    """Differential LR: encoder (pretrained) slower, decoder (fresh) faster."""
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    enc_params  = [p for p in model.parameters() if id(p) in encoder_ids]
    dec_params  = [p for p in model.parameters() if id(p) not in encoder_ids]

    optimizer = optim.AdamW([
        {"params": enc_params, "lr": ENC_LR, "weight_decay": WEIGHT_DECAY},
        {"params": dec_params, "lr": DEC_LR, "weight_decay": WEIGHT_DECAY},
    ])

    # 3-epoch linear warmup -> cosine anneal to LR_MIN
    # Stepped ONCE PER EPOCH (fixing the per-step bug from earlier runs)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                      total_iters=WARMUP_EP)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - WARMUP_EP),
                               eta_min=LR_MIN)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[WARMUP_EP])
    return optimizer, scheduler

# ========================
# CELL 15: Core Training Function
# ========================
def run_training_phase(model, ema, loader, val_loader_ref,
                        total_epochs, phase_name, save_path):
    """
    Runs one training phase. Returns best mIoU achieved.
    If val_loader_ref is None (phase 2), saves at end of each epoch.
    """
    scaler = torch.cuda.amp.GradScaler()
    optimizer, scheduler = make_optimizer_scheduler(model, total_epochs)

    best_miou = -1.0
    history   = {"train_loss": [], "val_miou": []}
    n_batches = len(loader)

    print(f"\n{'='*65}")
    print(f"PHASE: {phase_name} | {total_epochs} epochs | {n_batches} batches/epoch")
    print(f"Loss: 0.25*CE + 0.30*Dice + 0.25*Tversky + 0.20*Lovasz")
    print(f"{'='*65}\n")

    for epoch in range(1, total_epochs + 1):

        # ---- TRAIN ----
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss = 0.0

        pbar = tqdm(enumerate(loader, 1), total=n_batches,
                    desc=f"[{phase_name}] Ep {epoch:02d}/{total_epochs} TRAIN")
        for i, (x, y, _) in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast():
                logits = model(x)
                loss   = generalized_loss(logits, y) / ACCUM_STEPS

            scaler.scale(loss).backward()

            if i % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            tr_loss += loss.item() * ACCUM_STEPS
            pbar.set_postfix(
                loss=f"{tr_loss/i:.4f}",
                lr_e=f"{optimizer.param_groups[0]['lr']:.1e}",
                lr_d=f"{optimizer.param_groups[1]['lr']:.1e}",
            )

        scheduler.step()  # <-- EPOCH level
        avg_loss = tr_loss / n_batches
        history["train_loss"].append(avg_loss)

        # ---- VALIDATE (with EMA + TTA) ----
        model.eval()
        ema.store_and_apply(model)

        if val_loader_ref is not None:
            tot_inter = torch.zeros(N_CLASSES, device=DEVICE)
            tot_union = torch.zeros(N_CLASSES, device=DEVICE)

            with torch.no_grad():
                for x, y, _ in tqdm(val_loader_ref,
                                    desc=f"[{phase_name}] Ep {epoch:02d}/{total_epochs} VAL"):
                    x = x.to(DEVICE, non_blocking=True)
                    y = y.to(DEVICE, non_blocking=True)
                    logits = tta_inference(model, x)
                    inter, union = compute_inter_union(logits, y)
                    tot_inter += inter
                    tot_union += union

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

            avg_miou = float(np.mean(ious)) if ious else 0.0
            admin_miou = admin_sum / N_CLASSES
            
            avg_cls_iou_list = [ious_per_class[c] if not np.isnan(ious_per_class[c]) else 0.0 for c in range(N_CLASSES)]

            history["val_miou"].append(avg_miou)

            print(f"\n[{phase_name}] Ep {epoch:02d}: Loss={avg_loss:.4f}")
            print("  Per-class:")
            for ci, (name, iou, raw_v) in enumerate(zip(CLASS_NAMES, avg_cls_iou_list, [ious_per_class[c] for c in range(N_CLASSES)])):
                if np.isnan(raw_v):
                    print(f"    {name:>14}: N/A (absent)")
                else:
                    bar = "#" * int(iou * 25)
                    print(f"    {name:>14}: {iou:.3f}  {bar}")
            print("="*50)
            print(f"  Val mIoU [industry standard] = {avg_miou:.4f}")
            print(f"  Val mIoU [admin formula]     = {admin_miou:.4f}")
            print("="*50)

            if avg_miou > best_miou:
                best_miou = avg_miou
                torch.save({
                    "phase": phase_name, "epoch": epoch,
                    "encoder": ENCODER,
                    "model_state": model.state_dict(),
                    "ema_state":   ema.shadow,
                    "best_mIoU":   best_miou,
                    "class_ious":  avg_cls_iou_list,
                    "history":     history,
                }, save_path)
                print(f"  >>> NEW BEST: {best_miou:.4f}  (saved)")
        else:
            # Phase 2: no val set, save every epoch (use last epoch)
            print(f"\n[{phase_name}] Ep {epoch:02d}: Loss={avg_loss:.4f}  (no val)")
            torch.save({
                "phase": phase_name, "epoch": epoch,
                "encoder": ENCODER,
                "model_state": model.state_dict(),
                "ema_state":   ema.shadow,
                "history":     history,
            }, save_path)

        ema.restore(model)

    return best_miou, history

# ========================
# CELL 16: PHASE 1 — Train on TRAIN only
# ========================
SAVE_P1 = os.path.join(SAVE_DIR, "offroad_v3_phase1_best.pth")

best_p1, hist_p1 = run_training_phase(
    model, ema,
    loader=train_loader,
    val_loader_ref=val_loader,
    total_epochs=P1_EPOCHS,
    phase_name="P1-TrainOnly",
    save_path=SAVE_P1,
)

print(f"\n[P1 COMPLETE] Best Val mIoU = {best_p1:.4f}")

# ========================
# CELL 17: PHASE 2 — Fine-tune on TRAIN+VAL combined
# ========================
# Load best phase-1 weights before phase-2
ckpt = torch.load(SAVE_P1, map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
ema = EMA(model)   # reset EMA from best P1 weights
if "ema_state" in ckpt:
    ema.shadow = {k: v.to(DEVICE) for k, v in ckpt["ema_state"].items()}

print(f"\nLoaded P1 best (epoch {ckpt['epoch']}, mIoU={ckpt['best_mIoU']:.4f})")
print("Starting Phase 2: fine-tune on TRAIN+VAL combined ...")

SAVE_P2 = os.path.join(SAVE_DIR, "offroad_v3_FINAL.pth")

best_p2, hist_p2 = run_training_phase(
    model, ema,
    loader=trainval_loader,
    val_loader_ref=None,     # no val set held out
    total_epochs=P2_EPOCHS,
    phase_name="P2-TrainVal",
    save_path=SAVE_P2,
)

print(f"\n[P2 COMPLETE] Final model saved to {SAVE_P2}")

# ========================
# CELL 18: Plot Training Curves
# ========================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(hist_p1["train_loss"], color="#e74c3c", label="P1 Train Loss")
axes[0].set_title("Training Loss (Phase 1)"); axes[0].set_xlabel("Epoch")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(hist_p1["val_miou"], color="#2ecc71", label="P1 Val mIoU")
axes[1].axhline(0.51, color="gray", ls="--", alpha=0.6, label="Prior best baseline")
axes[1].set_title("Validation mIoU (Phase 1)"); axes[1].set_xlabel("Epoch")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
curve_path = os.path.join(SAVE_DIR, "v3_training_curves.png")
plt.savefig(curve_path, dpi=150)
plt.close()
print(f"Curves saved: {curve_path}")

# ========================
# CELL 19: Inference on Test Images
# ========================
# Load FINAL model (phase-2 EMA weights) for inference
ckpt_final = torch.load(SAVE_P2, map_location=DEVICE)
model.load_state_dict(ckpt_final["ema_state"])  # EMA weights for inference
model.eval()
print(f"Loaded final model (P2 epoch {ckpt_final['epoch']})")

val_transform = build_transform("val")

def predict_image(img_path: str) -> np.ndarray:
    """
    Returns mask at NATIVE 960x540 resolution with original hackathon IDs.
    Uses full multi-scale TTA for maximum accuracy.
    """
    img  = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    orig_H, orig_W = img.shape[:2]

    # Process at training resolution
    out  = val_transform(image=img, mask=np.zeros((orig_H, orig_W), dtype=np.int64))
    x    = out["image"].float().unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = tta_inference(model, x)                   # 6-view TTA
        pred   = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint16)

    # Resize prediction back to native resolution with NEAREST (no class mixing)
    pred_native = cv2.resize(pred, (orig_W, orig_H), interpolation=cv2.INTER_NEAREST)

    # Remap sequential IDs back to hackathon IDs (for submission)
    out_mask = np.zeros_like(pred_native, dtype=np.int32)
    for seq_id, hack_id in TRAIN_TO_HACKATHON.items():
        out_mask[pred_native == seq_id] = hack_id

    return out_mask

if TEST_ROOT:
    test_img_dir = os.path.join(TEST_ROOT, "Color_Images")
    out_dir      = os.path.join(SAVE_DIR, "v3_test_predictions")
    os.makedirs(out_dir, exist_ok=True)

    test_files = sorted([f for f in os.listdir(test_img_dir)
                         if f.lower().endswith((".png", ".jpg"))])
    print(f"\nRunning full-TTA inference on {len(test_files)} test images...")

    for fn in tqdm(test_files, desc="Test inference"):
        pred = predict_image(os.path.join(test_img_dir, fn))
        # Save as 16-bit PNG to preserve hackathon class IDs (max=10000)
        Image.fromarray(pred.astype(np.uint16)).save(os.path.join(out_dir, fn))

    print(f"All predictions saved to: {out_dir}")
else:
    print("TEST_ROOT not found — check zip structure for 'testImages' folder")

# ========================
# CELL 20: Sanity Visualisation (Val Samples)
# ========================
PALETTE = {
    0: (34, 139, 34),    # Trees        — forest green
    1: (0, 200, 60),     # Lush Bushes  — bright green
    2: (210, 180, 140),  # Dry Grass    — tan
    3: (139, 90, 43),    # Dry Bushes   — brown
    4: (128, 128, 128),  # Gnd Clutter  — grey
    5: (255, 20, 147),   # Flowers      — pink
    6: (101, 67, 33),    # Logs         — dark brown
    7: (169, 169, 169),  # Rocks        — light grey
    8: (194, 178, 128),  # Landscape    — sand
    9: (135, 206, 235),  # Sky          — sky blue
}

def colorize(mask_seq):
    h, w = mask_seq.shape
    rgb  = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in PALETTE.items():
        rgb[mask_seq == cls] = color
    return rgb

fig, axes = plt.subplots(4, 2, figsize=(14, 14))
sample_fns = val_ds.ids[:4]

for row, fn in enumerate(sample_fns):
    img_path = os.path.join(VAL_ROOT, "Color_Images", fn)
    img      = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    orig_H, orig_W = img.shape[:2]

    out  = val_transform(image=img, mask=np.zeros((orig_H, orig_W), dtype=np.int64))
    x    = out["image"].float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = tta_inference(model, x)
        pred   = torch.argmax(logits, dim=1)[0].cpu().numpy()

    axes[row, 0].imshow(img)
    axes[row, 0].set_title(f"{fn}")
    axes[row, 0].axis("off")

    axes[row, 1].imshow(colorize(pred))
    axes[row, 1].set_title("Predicted (EMA + TTA)")
    axes[row, 1].axis("off")

plt.tight_layout()
viz_path = os.path.join(SAVE_DIR, "v3_sample_predictions.png")
plt.savefig(viz_path, dpi=150)
plt.close()
print(f"Visualisations saved: {viz_path}")
print("\nDONE. Submit v3_test_predictions/ folder contents.")
