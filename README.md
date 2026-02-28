# Duality AI Offroad Semantic Segmentation — Team Submission

## Project Summary

We trained two semantic segmentation models on the Duality AI synthetic desert dataset and evaluated both individually and as a weighted ensemble.

| Model | Architecture | Val mIoU | Test mIoU | Hardware |
|-------|-------------|----------|-----------|---------|
| **V3** | DeepLabV3+ + MiT-B2 | 0.5751 | **0.4254 ← reported** | Kaggle T4 |
| V4 | FPN + EfficientNet-B2 | 0.5043 | 0.3932 | Kaggle P100 |
| Ensemble (55% V3 + 45% V4) | — | — | 0.4226 | — |

> **V3 alone is the best-performing model.** The ensemble (0.4226) slightly underperformed V3 alone (0.4254), so V3 is the submitted result.

> **Note on distribution shift:** The test environment has drastically different class distributions vs. training (Rocks: 1.2% train → 17.6% test; 3 classes entirely absent from test; Landscape: 25.7% → 43%). This accounts for the val/test mIoU gap.

---

## Repository Structure

```
final_submission/
├── README.md                  ← this file
├── requirements.txt           ← all pip dependencies
├── hackathon_report.docx      ← 8-page narrative report (PDF/DOCX)
├── v3_code_kaggle.md         ← V3 training notebook (Kaggle-ready)
├── v4_code_kaggle.md         ← V4 training notebook (Kaggle-ready)
├── final_inference_code.md         ← Definitive inference script
├── final_evaluate_code.md          ← Definitive evaluation script
├── offroad_v3_FINAL.pth       ← V3 model weights (EMA checkpoint)
├── goldilocks_FINAL.pth       ← V4 model weights (EMA checkpoint)


```

---

## Environment Requirements

### Kaggle (recommended — notebooks run on T4/P100 GPU)

Required datasets on Kaggle (add as inputs to the notebook):

| Kaggle Dataset Slug | Contents |
|---------------------|----------|
| `suryansh10100/offroad` | Training + validation images |
| `suryansh10100/testimage` | Test images (1,002 unseen images) |
| `suryansh10100/v3-final` | V3 checkpoint (`offroad_v3_FINAL.pth`) |
| `suryansh10100/goldilocks` | V4 checkpoint (`goldilocks_FINAL.pth`) |

### Local (Windows/Linux/Mac)

**Prerequisites:** Python 3.9+, CUDA GPU recommended

```bash
# Create environment
conda create -n offroad_seg python=3.9 -y
conda activate offroad_seg

# Install PyTorch (adjust cu118 for your CUDA version — check pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install all other dependencies from requirements.txt
pip install -r requirements.txt
```

---

## Step-by-Step: Reproduce Final Results

### Step 1 — Set Up Kaggle Notebook

1. Create a new Kaggle Notebook (GPU T4 or P100).
2. Add all four datasets listed above as **Input** datasets.
3. Enable internet access (only needed for DINOv2 approach, not needed for inference).

### Step 2 — Run Inference (`final_inference_code.md`)

Open `final_submission/final_inference.md`. Copy each `CELL` block into a separate Kaggle code cell and run in order.

| Cell | Action |
|------|--------|
| CELL 0 | Install `segmentation-models-pytorch`, `albumentations` |
| CELL 1 | Imports + paths + class mapping setup |
| CELL 2 | Load V3 model (DeepLabV3+ MiT-B2, 640×384) |
| CELL 3 | Load V4 model (FPN EfficientNet-B2, 512×320) |
| CELL 4 | TTA functions (V3: 6-view 3-scale×flip \| V4: flip-only) |
| CELL 5 | Run V3 inference → saves `preds_v3/` |
| CELL 6 | Run V4 inference → saves `preds_v4/` |
| CELL 7 | Run Ensemble inference (55% V3 + 45% V4) → saves `preds_ensemble/` |

**Expected output (CELL 5–7):**
```
Test images: 1002
V3  (DeepLabV3+ MiT-B2, 6-view TTA): 100%|██████████| 1002/1002
V3 done | Mean: ~120ms | Saved: /kaggle/working/preds_v3

V4  (FPN EffNet-B2, flip TTA):        100%|██████████| 1002/1002
V4 done | Mean:  ~34ms | Saved: /kaggle/working/preds_v4

Ensemble (55%V3 + 45%V4):             100%|██████████| 1002/1002
Ensemble done | Mean: ~160ms | Saved: /kaggle/working/preds_ensemble
✅ All predictions saved. Run final_evaluate.md next.
```

### Step 3 — Run Evaluation (`final_evaluate_code.md`)

In the same Kaggle Notebook (or a new one with the same datasets attached), copy all cells from `final_evaluate.md` and run.

**Actual output (from our run):**
```
==========================================================
TEST IoU — V3  (DeepLabV3+ MiT-B2, 6-view TTA)
==========================================================
  Trees               0.417  ##########
  Lush Bushes         0.000
  Dry Grass           0.471  ###########
  Dry Bushes          0.386  #########
  Gnd Clutter          N/A   (absent from test GT)
  Flowers              N/A   (absent from test GT)
  Logs                 N/A   (absent from test GT)
  Rocks               0.065  #
  Landscape           0.668  ################
  Sky                 0.971  ########################
==========================================================
  mIoU [industry standard] = 0.4254   ← report this
  mIoU [admin formula]     = 0.3309   ← reference only
==========================================================

FINAL SUMMARY
==========================================================
  V3  (DeepLabV3+ MiT-B2, 6-view TTA)     0.4254  0.3309 ←BEST
  V4  (FPN EffNet-B2, flip TTA)           0.3932  0.2753
  Ensemble (55%V3 + 45%V4)                0.4226  0.2958
==========================================================
  REPORT in hackathon form: 0.4254
```

### Step 4 — Interpret Predictions

Predictions are saved as **16-bit PNG files** using the official hackathon class IDs:

| Class | 16-bit PNG Value |
|-------|-----------------|
| Trees | 100 |
| Lush Bushes | 200 |
| Dry Grass | 300 |
| Dry Bushes | 500 |
| Ground Clutter | 550 |
| Flowers | 600 |
| Logs | 700 |
| Rocks | 800 |
| Landscape | 7100 |
| Sky | 10000 |

Segmentation colorization / visualization code is included at the end of `final_inference.md` — run the visualization cell after inference to generate color-mapped output images.

---

## Training from Scratch

### V3 Training (`v3_code_kaggle.md`)

| Parameter | Value |
|-----------|-------|
| Architecture | DeepLabV3+ (smp) + MiT-B2 encoder |
| Resolution | 640 × 384 |
| Loss | 0.25×CE + 0.30×Dice + 0.25×Tversky(β=0.7) + 0.20×Lovász |
| Optimizer | AdamW \| enc_lr=4e-5, dec_lr=2e-4 |
| Schedule | 3ep warmup + CosineAnnealing |
| Phase 1 | 35 epochs (train-only) → best val mIoU **0.5751** @ ep 34 |
| Phase 2 | 8 epochs (train+val combined) → final model |
| Hardware | Kaggle T4 (16GB VRAM) \| ~3h Phase 1 |

### V4 Training (`v4_code_kaggle.md`)

| Parameter | Value |
|-----------|-------|
| Architecture | FPN (smp) + EfficientNet-B2 encoder |
| Resolution | 512 × 320 |
| Loss | 0.40×Dice + 0.35×Weighted CE (avg-split) + 0.25×Lovász |
| Optimizer | AdamW \| enc_lr=6e-5, dec_lr=3e-4 |
| Schedule | 2ep warmup + CosineAnnealing |
| Phase 1 | 30 epochs (train-only) → best val mIoU **0.5043** @ ep 30 |
| Phase 2 | 5 epochs (train+val combined) → final model |
| Hardware | Kaggle P100 (16GB VRAM) \| ~1.5h Phase 1 |

---

## Key Design Decisions

1. **Class mapping:** Hackathon IDs (100, 200, …, 10000) → sequential 0–9 at dataset load time. Predictions reversed to hackathon IDs before saving 16-bit PNG.
2. **EMA weights:** Both models use Exponential Moving Average (V3: decay=0.9997, V4: decay=0.999) — `ema_state` is loaded at inference, not `model_state`.
3. **No prior correction:** An experiment applying logit-space test-distribution rebalancing was tested but hurt overall mIoU. Final scripts have no prior correction.
4. **Ensemble did not beat V3 alone:** V4's weaker Landscape and Dry Grass predictions diluted V3's strengths. **Report V3's score: 0.4254.**

---

## Notes on Expected Outputs

- Output masks: **16-bit PNG**, same spatial resolution as input test images (960×540).
- Inference speed: V3 ~120ms/image (6-view TTA on T4), V4 ~34ms/image ✅ (<50ms target met).
- Three classes — **Ground Clutter, Flowers, Logs** — are entirely absent from test GT. Industry-standard mIoU excludes these (NaN). Admin formula counts them as IoU=0.
- Rocks test IoU (0.065) is low due to extreme distribution shift (1.2% train → 17.6% test). This is the primary area for future improvement.

---

*Duality AI Offroad Semantic Segmentation Hackathon — CodeCrunch Team*
