# Lightning AI GPU Setup Guide — CheXpert Classifier

## Recommended GPU Choice

| GPU | VRAM | Best For | Cost |
|-----|------|----------|------|
| **L4** | 24 GB | EfficientNet-B4, Swin-Tiny, DeiT-Small | Cheapest option |
| **L40S** | 48 GB | All 4 models comfortably, ViT-B/16 | Recommended |
| **A100 40GB** | 40 GB | All 4 models + faster training | Fastest option |

> **My recommendation: L40S (48GB)** — fits all 4 models, won't OOM, trains faster than L4.
> If L40S is not available, use L4 but reduce `batch_size` to **16** for ViT-B/16.

---

## Step-by-Step: Lightning AI Setup

### Step 1 — Create a Studio
1. Go to [lightning.ai](https://lightning.ai) → **New Studio**
2. Select GPU: **L40S (48GB)** or **L4 (24GB)**
3. Framework: **PyTorch** (pre-installed)

### Step 2 — Upload the Notebook
Upload `chexpert_classifier.py` to your studio, then open a terminal:
```bash
# Convert to Jupyter notebook (optional)
pip install jupytext
jupytext --to notebook chexpert_classifier.py -o chexpert_classifier.ipynb
jupyter notebook chexpert_classifier.ipynb
```
Or just run directly:
```bash
python chexpert_classifier.py
```

### Step 3 — Get CheXpert Dataset
```bash
# Option A: Download via Kaggle (easiest)
pip install kaggle
# Upload your kaggle.json API key first, then:
kaggle datasets download -d ashery/chexpert
unzip chexpert.zip -d ./CheXpert-v1.0-small

# Option B: Direct from Stanford (requires form submission)
# https://stanfordmlgroup.github.io/competitions/chexpert/
# Download CheXpert-v1.0-small (~11GB)
```

### Step 4 — Install Dependencies
```bash
pip install timm pytorch-grad-cam scikit-learn matplotlib seaborn tqdm openpyxl
```

### Step 5 — Run
```bash
python chexpert_classifier.py
```

---

## VRAM Usage Per Model

| Model | Batch=32 VRAM | Batch=16 VRAM |
|-------|--------------|--------------|
| EfficientNet-B4 | ~8 GB | ~5 GB |
| Swin-Transformer-Tiny | ~10 GB | ~6 GB |
| DeiT-Small | ~9 GB | ~5 GB |
| ViT-B/16 | ~16 GB | ~9 GB |

> On **L4 (24GB)**: Use `batch_size=32` for CNN/Swin/DeiT, reduce to `batch_size=16` for ViT-B/16.
> On **L40S (48GB)**: Use `batch_size=32` for all models.

---

## Expected Training Times (per model, 30 epochs max)

| Model | L4 (24GB) | L40S (48GB) | A100 (40GB) |
|-------|-----------|-------------|-------------|
| EfficientNet-B4 | ~2–3 hr | ~1.5–2 hr | ~1–1.5 hr |
| Swin-Tiny | ~2–3 hr | ~1.5–2 hr | ~1–1.5 hr |
| DeiT-Small | ~2–3 hr | ~1.5–2 hr | ~1–1.5 hr |
| ViT-B/16 | ~3–5 hr | ~2–3 hr | ~1.5–2 hr |
| **Total** | **~9–14 hr** | **~6–9 hr** | **~5–7 hr** |

> Early stopping (patience=5) will likely stop most models before epoch 30, cutting time significantly.

---

## Quick Config Adjustments for L4 (24GB)

Open `chexpert_classifier.py` and change the `CONFIG` block:
```python
CONFIG = {
    ...
    "batch_size": 16,   # reduce from 32 → 16 for L4
    "epochs": 20,       # reduce if time is limited
    "num_workers": 2,   # reduce if CPU is slow
    ...
}
```

---

## What to Send Me After Training

Once training is done, download from `./results/` and send:

```
results/
├── results_final.xlsx          ← main metrics table
├── all_results.json            ← complete per-class AUC data
├── comparison_bar.png          ← bar chart
├── per_class_auc_heatmap.png   ← heatmap
├── training_curves.png         ← loss/AUC curves
├── roc_curves.png              ← ROC curves
├── gradcam_efficientnet.png    ← Grad-CAM
└── attention_vit.png           ← attention maps
```

I will generate the final **IEEE two-column mini project report** from these results.

---

## Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `batch_size` to 16 or 8 |
| `FileNotFoundError` on CSV | Check `data_root` path in CONFIG |
| `KeyError` on pathology column | CheXpert column names are exact — verify CSV header |
| `timm model not found` | Run `pip install --upgrade timm` |
| Grad-CAM import error | Run `pip install pytorch-grad-cam` |
| Training very slow | Ensure GPU is selected in Lightning AI studio |
