# ================================================================
# friend_inference.md — Inference Script for Friend's ResNet50 UNet
# 
# Kaggle dataset paths:
#   Test Images:   /kaggle/input/datasets/bigoone/offroad-dataset/New folder/Offroad_Segmentation_testImages
#   Model Weights: /kaggle/input/friend-model/best_model.pth (Adjust folder name if needed)
# ================================================================

# ========================
# CELL 0: Install
# ========================
!pip -q install segmentation-models-pytorch albumentations

# ========================
# CELL 1: Imports + Setup
# ========================
import os, time
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import torchvision.models as models
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Paths (Exact Kaggle Structure) ────────────────────────────────
TEST_DIR   = "/kaggle/input/datasets/bigoone/offroad-dataset/New folder/Offroad_Segmentation_testImages"
MODEL_CKPT = "/kaggle/input/friend-model/best_model.pth" # Ensure you upload "best_model.pth" to a dataset named "friend-model"
SAVE_DIR   = "/kaggle/working/preds_friend"

os.makedirs(SAVE_DIR, exist_ok=True)

TEST_IMG_DIR = os.path.join(TEST_DIR, "Color_Images")
test_files   = sorted(f for f in os.listdir(TEST_IMG_DIR) if f.endswith(".png") or f.endswith(".jpg"))
print(f"Test images found: {len(test_files)}")

# ── Class mapping ─────────────────────────────────────────────────
HACKATHON_IDS  = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
SEQ_TO_HACK    = {i: h for i, h in enumerate(HACKATHON_IDS)}
N_CLASSES      = 10
IMG_SIZE       = 512

# ========================
# CELL 2: Define Friend's Model Architecture
# ========================
class ResNet50UNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        base = models.resnet50(weights=None) # Don't need pretrained weights for inference

        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.enc1 = base.layer1
        self.enc2 = base.layer2
        self.enc3 = base.layer3
        self.enc4 = base.layer4

        # Decoder with skip connections
        self.up4 = nn.ConvTranspose2d(2048,1024,2,stride=2)
        self.dec4 = self.conv_block(2048,1024)
        self.up3 = nn.ConvTranspose2d(1024,512,2,stride=2)
        self.dec3 = self.conv_block(1024,512)
        self.up2 = nn.ConvTranspose2d(512,256,2,stride=2)
        self.dec2 = self.conv_block(512,256)
        self.up1 = nn.ConvTranspose2d(256,128,2,stride=2)
        self.dec1 = self.conv_block(128+64,128)

        # Extra refinement
        self.refine = nn.Sequential(
            nn.Conv2d(128,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )

        self.final = nn.Conv2d(64,n_classes,1)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c,out_c,3,padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c,out_c,3,padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x0 = self.enc0(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        d4 = self.up4(x4)
        d4 = self.dec4(torch.cat([d4,x3],dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3,x2],dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2,x1],dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1,x0],dim=1))

        d1 = self.refine(d1)
        out = self.final(d1)
        out = F.interpolate(out, size=(IMG_SIZE,IMG_SIZE), mode="bilinear", align_corners=False)
        return out

# ========================
# CELL 3: Load Model Checkpoint
# ========================
model = ResNet50UNet(N_CLASSES).to(DEVICE)
if os.path.exists(MODEL_CKPT):
    model.load_state_dict(torch.load(MODEL_CKPT, map_location=DEVICE))
    print(f"✅ Successfully loaded friend's model weights from {MODEL_CKPT}")
else:
    raise FileNotFoundError(f"❌ Cannot find weights at {MODEL_CKPT}. Please ensure you uploaded 'best_model.pth' to the correct Kaggle input path.")

model.eval()

# ========================
# CELL 4: Preprocessing & Inference Functions
# ========================
normalize = T.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])

def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    W_nat, H_nat = img.size
    
    # Resize to the exact size the friend trained on
    img = TF.resize(img, (IMG_SIZE, IMG_SIZE))
    img = TF.to_tensor(img)
    img = normalize(img)
    
    x = img.unsqueeze(0).to(DEVICE)
    return x, H_nat, W_nat

def save_mask(pred_seq, H_nat, W_nat, path):
    """Upscales prediction back to native resolution and applies Hackathon IDs"""
    # Friend trained at 512x512, must resize back to native (e.g. 960x540) to be evaluated fairly
    pred = cv2.resize(pred_seq.astype(np.uint16), (W_nat, H_nat), interpolation=cv2.INTER_NEAREST)
    out  = np.zeros_like(pred, dtype=np.int32)
    for s, h in SEQ_TO_HACK.items(): 
        out[pred == s] = h
    Image.fromarray(out.astype(np.uint16)).save(path)

# ========================
# CELL 5: Run Inference
# ========================
times = []
for fn in tqdm(test_files, desc="Friend's Model [512x512, No TTA]"):
    x, H_nat, W_nat = preprocess(os.path.join(TEST_IMG_DIR, fn))
    
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        pred = torch.argmax(logits, dim=1)[0].cpu().numpy()
    times.append((time.perf_counter()-t0)*1000)
    
    save_mask(pred, H_nat, W_nat, os.path.join(SAVE_DIR, fn))

print(f"\nInference Complete | Mean Speed: {np.mean(times):.0f}ms / image")
print(f"✅ All predictions saved to {SAVE_DIR}. Run friend_evaluate.md next.")
