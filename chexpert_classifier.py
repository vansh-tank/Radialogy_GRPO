# %% [markdown]
# # CheXpert Multi-Label Classification — CNN vs Vision Transformer
# ### EfficientNet-B4 vs Swin-Transformer-Tiny
# Run on Lightning AI: L4 (24GB) | Estimated time: ~1–1.5 hours total

# %% [markdown]
# ## Cell 1: Install Dependencies

# %%
# !pip install -q grad-cam timm scikit-learn pandas matplotlib seaborn tqdm openpyxl kaggle

# %% [markdown]
# ## Cell 1b: Download CheXpert Dataset (auto)
#
# EASIEST METHOD — upload kaggle.json to Lightning AI:
# 1. Go to kaggle.com → Account → API → "Create New Token"
# 2. It downloads kaggle.json — open it, it looks like:
#      {"username":"your_name", "key":"abc123..."}
# 3. Drag & drop kaggle.json into the Lightning AI file browser
# 4. Run this cell — done.
#
# ALTERNATIVE — paste credentials directly below:
KAGGLE_USERNAME = "vanshtank2004"
KAGGLE_KEY      = "KGAT_e2c6b1dfe0d9349d58e0a3cff9e84c1c"

# %%
import os, json

DATASET_DIR = "."   # dataset extracted flat into root (train.csv, valid.csv, train/, valid/ are here)

if not os.path.exists(DATASET_DIR):
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    kaggle_dst = os.path.expanduser("~/.kaggle/kaggle.json")

    if KAGGLE_USERNAME and KAGGLE_KEY:
        # Write credentials from variables above
        with open(kaggle_dst, "w") as f:
            json.dump({"username": KAGGLE_USERNAME, "key": KAGGLE_KEY}, f)
        os.chmod(kaggle_dst, 0o600)
        print(f"✅ Credentials written for: {KAGGLE_USERNAME}")

    elif not os.path.exists(kaggle_dst):
        # Try moving uploaded kaggle.json from home dir
        kaggle_src = os.path.expanduser("~/kaggle.json")
        if os.path.exists(kaggle_src):
            os.rename(kaggle_src, kaggle_dst)
            os.chmod(kaggle_dst, 0o600)
            print("✅ kaggle.json moved to ~/.kaggle/")
        else:
            raise EnvironmentError(
                "No credentials found!\n"
                "Either: fill in KAGGLE_USERNAME + KAGGLE_KEY above,\n"
                "Or: upload kaggle.json to the Lightning AI home directory."
            )
    else:
        print("✅ kaggle.json already configured.")

    print("Downloading CheXpert (~11GB) — takes ~5–10 mins...")
    ret = os.system("kaggle datasets download -d ashery/chexpert --unzip -p .")
    if ret != 0:
        raise RuntimeError("Download failed — check credentials.")

    for name in os.listdir("."):
        if "chexpert" in name.lower() and os.path.isdir(name) and name != DATASET_DIR:
            os.rename(name, DATASET_DIR)
            print(f"Renamed '{name}' → '{DATASET_DIR}'")
            break
    print("✅ Dataset ready:", DATASET_DIR)
else:
    print("✅ Dataset already exists:", DATASET_DIR)

train_csv = os.path.join(DATASET_DIR, "train.csv")
val_csv   = os.path.join(DATASET_DIR, "valid.csv")
assert os.path.exists(train_csv), f"train.csv not found in {DATASET_DIR}"
assert os.path.exists(val_csv),   f"valid.csv not found in {DATASET_DIR}"
print("train.csv ✅  |  valid.csv ✅")

# %% [markdown]
# ## Cell 2: Imports

# %%
import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import timm

from sklearn.metrics import roc_auc_score, f1_score, roc_curve, auc
warnings.filterwarnings('ignore')

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %% [markdown]
# ## Cell 3: Configuration

# %%
CONFIG = {
    # Paths — update data_root to your CheXpert location
    "data_root":   "./CheXpert-v1.0-small",
    "save_dir":    "./checkpoints",
    "results_dir": "./results",

    # Dataset
    "image_size": 224,
    "uncertainty_policy": "zeros",   # 'zeros' or 'ones'
    "pathology_labels": [
        "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
        "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
        "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
        "Pleural Other", "Fracture", "Support Devices"
    ],

    # Training — SPEED MODE for L4 24GB (~1–1.5hr total for 2 models)
    "batch_size": 32,              # safe for L4 24GB
    "epochs": 8,                   # pretrained weights converge fast
    "early_stopping_patience": 3,  # cut dead epochs quickly
    "freeze_epochs": 2,            # freeze backbone for first N epochs
    "lr_backbone": 3e-4,           # higher LR → faster convergence
    "lr_head":     1e-3,
    "weight_decay": 0.01,
    "threshold": 0.5,

    # 2 Models: best CNN + best ViT for a clean CNN-vs-Transformer comparison
    "models": ["efficientnet_b4", "swin_tiny"],

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4,
}

NUM_CLASSES = len(CONFIG["pathology_labels"])
os.makedirs(CONFIG["save_dir"], exist_ok=True)
os.makedirs(CONFIG["results_dir"], exist_ok=True)
print("Config ready. Classes:", NUM_CLASSES)

# %% [markdown]
# ## Cell 4: Dataset Class

# %%
class CheXpertDataset(Dataset):
    def __init__(self, csv_path, img_root, transform=None, policy='zeros'):
        self.df = pd.read_csv(csv_path)
        self.img_root = img_root
        self.transform = transform
        self.labels = CONFIG["pathology_labels"]

        for col in self.labels:
            if col not in self.df.columns:
                self.df[col] = 0.0
            if policy == 'zeros':
                self.df[col] = self.df[col].fillna(0).replace(-1, 0)
            elif policy == 'ones':
                self.df[col] = self.df[col].fillna(0).replace(-1, 1)
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = str(row.get('Path', row.iloc[0]))
        # CSV paths look like "CheXpert-v1.0-small/train/..." but files are at "./train/..."
        # Strip the leading dataset folder prefix so paths resolve from img_root
        for prefix in ["CheXpert-v1.0-small/", "CheXpert-v1.0/"]:
            if path.startswith(prefix):
                path = path[len(prefix):]
                break
        img_path = os.path.join(self.img_root, path)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row[self.labels].values.astype(float), dtype=torch.float32)
        return image, label

# %% [markdown]
# ## Cell 5: Transforms

# %%
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
SZ   = CONFIG["image_size"]

train_transform = transforms.Compose([
    transforms.Resize((SZ + 32, SZ + 32)),
    transforms.RandomCrop(SZ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_transform = transforms.Compose([
    transforms.Resize((SZ, SZ)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# %% [markdown]
# ## Cell 6: DataLoaders

# %%
# Dataset extracted flat into root — override data_root to current directory
data_root = "."
train_csv = os.path.join(data_root, "train.csv")
val_csv   = os.path.join(data_root, "valid.csv")

train_dataset = CheXpertDataset(train_csv, data_root, train_transform, CONFIG["uncertainty_policy"])
val_dataset   = CheXpertDataset(val_csv,   data_root, val_transform,   CONFIG["uncertainty_policy"])

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                          shuffle=True,  num_workers=CONFIG["num_workers"], pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"],
                          shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)

print(f"Train samples: {len(train_dataset):,}")
print(f"Val   samples: {len(val_dataset):,}")

# %% [markdown]
# ## Cell 7: Compute Class Weights (for imbalance)

# %%
def compute_pos_weight(dataset):
    all_labels = np.array([dataset[i][1].numpy() for i in range(min(5000, len(dataset)))])
    pos = all_labels.sum(axis=0) + 1e-6
    neg = (1 - all_labels).sum(axis=0) + 1e-6
    return torch.tensor(neg / pos, dtype=torch.float32)

print("Computing class weights (sampling 5000 examples)...")
pos_weight = compute_pos_weight(train_dataset)
print("pos_weight computed:", pos_weight.shape)

# %% [markdown]
# ## Cell 8: Model Factory

# %%
def get_model(name, num_classes=NUM_CLASSES, pretrained=True):
    if name == "efficientnet_b4":
        model = timm.create_model('efficientnet_b4', pretrained=pretrained, num_classes=num_classes)

    elif name == "swin_tiny":
        model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=num_classes)

    elif name == "deit_small":
        model = timm.create_model('deit_small_patch16_224', pretrained=pretrained, num_classes=num_classes)

    elif name == "vit_b16":
        model = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=num_classes)

    else:
        raise ValueError(f"Unknown model: {name}")

    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  {name}: {total:.1f}M parameters")
    return model

# Test all models
print("Loading models (ImageNet pretrained):")
for m in CONFIG["models"]:
    _ = get_model(m)

# %% [markdown]
# ## Cell 9: Training & Evaluation Functions

# %%
def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss = 0
    for images, labels in tqdm(loader, desc="  train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device, threshold=CONFIG["threshold"]):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  eval ", leave=False):
            images = images.to(device)
            with torch.cuda.amp.autocast():
                outputs = torch.sigmoid(model(images))
            all_preds.append(outputs.cpu().numpy())
            all_labels.append(labels.numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    binary = (preds >= threshold).astype(int)

    # Per-class AUC
    per_class_auc = {}
    for i, name in enumerate(CONFIG["pathology_labels"]):
        try:
            per_class_auc[name] = round(roc_auc_score(labels[:, i], preds[:, i]), 4)
        except ValueError:
            per_class_auc[name] = float('nan')

    macro_auc = round(float(np.nanmean(list(per_class_auc.values()))), 4)
    macro_f1  = round(float(f1_score(labels, binary, average='macro', zero_division=0)), 4)

    # Avg sensitivity / specificity
    sens_list, spec_list = [], []
    for i in range(NUM_CLASSES):
        tp = ((binary[:, i] == 1) & (labels[:, i] == 1)).sum()
        fn = ((binary[:, i] == 0) & (labels[:, i] == 1)).sum()
        tn = ((binary[:, i] == 0) & (labels[:, i] == 0)).sum()
        fp = ((binary[:, i] == 1) & (labels[:, i] == 0)).sum()
        sens_list.append(tp / (tp + fn + 1e-8))
        spec_list.append(tn / (tn + fp + 1e-8))

    return {
        "macro_auc":    macro_auc,
        "per_class_auc": per_class_auc,
        "macro_f1":     macro_f1,
        "sensitivity":  round(float(np.mean(sens_list)), 4),
        "specificity":  round(float(np.mean(spec_list)), 4),
        "preds":        preds,
        "labels":       labels,
    }

# %% [markdown]
# ## Cell 10: Training Loop (runs both models)

# %%
all_results = {}
device = CONFIG["device"]

for model_name in CONFIG["models"]:
    print(f"\n{'='*60}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'='*60}")

    model = get_model(model_name).to(device)

    # --- SPEED MODE: Freeze backbone, only train head for first N epochs ---
    FREEZE_EPOCHS = CONFIG.get("freeze_epochs", 2)

    def freeze_backbone(m):
        for name, param in m.named_parameters():
            if 'head' not in name and 'classifier' not in name:
                param.requires_grad = False

    def unfreeze_backbone(m):
        for param in m.parameters():
            param.requires_grad = True

    freeze_backbone(model)
    print(f"  Backbone frozen for first {FREEZE_EPOCHS} epoch(s).")

    # Differential LR — lower for backbone, higher for head
    head_params     = [p for n, p in model.named_parameters() if ('head' in n or 'classifier' in n) and p.requires_grad]
    backbone_params = [p for n, p in model.named_parameters() if 'head' not in n and 'classifier' not in n and p.requires_grad]

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': CONFIG["lr_backbone"]},
        {'params': head_params,     'lr': CONFIG["lr_head"]},
    ], weight_decay=CONFIG["weight_decay"])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    scaler    = torch.cuda.amp.GradScaler()

    best_auc   = 0.0
    patience_c = 0
    history    = {"train_loss": [], "val_auc": []}
    t_start    = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        # Unfreeze backbone after freeze_epochs
        if epoch == FREEZE_EPOCHS + 1:
            unfreeze_backbone(model)
            # Re-build optimizer with all params now trainable
            optimizer = optim.AdamW([
                {'params': [p for n, p in model.named_parameters() if 'head' not in n and 'classifier' not in n], 'lr': CONFIG["lr_backbone"]},
                {'params': [p for n, p in model.named_parameters() if 'head' in n or 'classifier' in n],          'lr': CONFIG["lr_head"]},
            ], weight_decay=CONFIG["weight_decay"])
            print(f"  ✅ Backbone unfrozen at epoch {epoch} — full fine-tuning begins.")

        loss = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        metrics = evaluate(model, val_loader, device)
        scheduler.step()

        history["train_loss"].append(loss)
        history["val_auc"].append(metrics["macro_auc"])

        print(f"  Epoch {epoch:02d}/{CONFIG['epochs']} | Loss: {loss:.4f} | "
              f"Macro-AUC: {metrics['macro_auc']:.4f} | F1: {metrics['macro_f1']:.4f}")

        if metrics["macro_auc"] > best_auc:
            best_auc = metrics["macro_auc"]
            torch.save(model.state_dict(), f"{CONFIG['save_dir']}/{model_name}_best.pth")
            best_metrics = metrics
            patience_c = 0
        else:
            patience_c += 1
            if patience_c >= CONFIG["early_stopping_patience"]:
                print(f"  Early stopping at epoch {epoch}.")
                break

    elapsed = (time.time() - t_start) / 60
    print(f"\n  Best Macro-AUC: {best_auc:.4f} | Time: {elapsed:.1f} min")

    all_results[model_name] = {
        "macro_auc":    best_metrics["macro_auc"],
        "macro_f1":     best_metrics["macro_f1"],
        "sensitivity":  best_metrics["sensitivity"],
        "specificity":  best_metrics["specificity"],
        "per_class_auc": best_metrics["per_class_auc"],
        "history":      history,
        "train_time_min": round(elapsed, 1),
    }

    # Free VRAM before next model
    del model
    torch.cuda.empty_cache()

print("\n✅ All models trained!")

# %% [markdown]
# ## Cell 11: Save Raw Results

# %%
# Save JSON
with open(f"{CONFIG['results_dir']}/all_results.json", 'w') as f:
    json.dump(all_results, f, indent=2)

# Save summary CSV
rows = []
for mname, res in all_results.items():
    row = {"model": mname, "macro_auc": res["macro_auc"],
           "macro_f1": res["macro_f1"],
           "sensitivity": res["sensitivity"],
           "specificity":  res["specificity"],
           "train_time_min": res["train_time_min"]}
    row.update({f"auc_{k.replace(' ','_')}": v for k, v in res["per_class_auc"].items()})
    rows.append(row)

df_results = pd.DataFrame(rows)
df_results.to_csv(f"{CONFIG['results_dir']}/results_summary.csv", index=False)
print(df_results[["model","macro_auc","macro_f1","sensitivity","specificity","train_time_min"]])

# %% [markdown]
# ## Cell 12: Comparison Table Plot

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("CheXpert Classification — Model Comparison", fontsize=14, fontweight='bold')

models_sorted = df_results.sort_values("macro_auc", ascending=False)
colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']

# Macro-AUC bar
axes[0].barh(models_sorted["model"], models_sorted["macro_auc"], color=colors)
axes[0].set_xlabel("Macro AUC-ROC")
axes[0].set_title("Macro AUC-ROC")
axes[0].set_xlim(0.5, 1.0)
for i, v in enumerate(models_sorted["macro_auc"]):
    axes[0].text(v + 0.002, i, f"{v:.4f}", va='center', fontsize=9)

# Macro F1
axes[1].barh(models_sorted["model"], models_sorted["macro_f1"], color=colors)
axes[1].set_xlabel("Macro F1")
axes[1].set_title("Macro F1 Score")
axes[1].set_xlim(0, 1.0)

# Sensitivity vs Specificity
x = np.arange(len(df_results))
w = 0.35
axes[2].bar(x - w/2, models_sorted["sensitivity"], w, label="Sensitivity", color='#3498db')
axes[2].bar(x + w/2, models_sorted["specificity"], w, label="Specificity", color='#e67e22')
axes[2].set_xticks(x)
axes[2].set_xticklabels(models_sorted["model"], rotation=15, ha='right')
axes[2].set_title("Sensitivity vs Specificity")
axes[2].legend()

plt.tight_layout()
plt.savefig(f"{CONFIG['results_dir']}/comparison_bar.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: comparison_bar.png")

# %% [markdown]
# ## Cell 13: Per-Class AUC Heatmap

# %%
heatmap_data = {}
for mname, res in all_results.items():
    heatmap_data[mname] = res["per_class_auc"]

df_heatmap = pd.DataFrame(heatmap_data).T
df_heatmap = df_heatmap[CONFIG["pathology_labels"]]

plt.figure(figsize=(16, 4))
sns.heatmap(df_heatmap.astype(float), annot=True, fmt=".3f", cmap="RdYlGn",
            vmin=0.5, vmax=1.0, linewidths=0.5,
            xticklabels=[l.replace(' ', '\n') for l in CONFIG["pathology_labels"]])
plt.title("Per-Class AUC-ROC by Model", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{CONFIG['results_dir']}/per_class_auc_heatmap.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: per_class_auc_heatmap.png")

# %% [markdown]
# ## Cell 14: Training Curves

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Training History per Model", fontsize=13, fontweight='bold')

for ax, mname in zip(axes.flatten(), CONFIG["models"]):
    h = all_results[mname]["history"]
    epochs = range(1, len(h["train_loss"]) + 1)
    ax2 = ax.twinx()
    ax.plot(epochs, h["train_loss"], 'r-', label="Train Loss", linewidth=1.5)
    ax2.plot(epochs, h["val_auc"], 'b-', label="Val AUC", linewidth=1.5)
    ax.set_title(mname, fontweight='bold')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss", color='r')
    ax2.set_ylabel("Macro AUC", color='b')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig(f"{CONFIG['results_dir']}/training_curves.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Cell 15: Grad-CAM Visualization (EfficientNet-B4)

# %%
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    print("Loading best EfficientNet-B4 for Grad-CAM...")
    eff_model = get_model("efficientnet_b4").to(device)
    eff_model.load_state_dict(torch.load(f"{CONFIG['save_dir']}/efficientnet_b4_best.pth"))
    eff_model.eval()

    # Get a sample batch
    sample_images, sample_labels = next(iter(val_loader))
    sample_image = sample_images[0:1].to(device)

    # Target layer: last block of EfficientNet
    target_layers = [eff_model.blocks[-1]]

    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    fig.suptitle("Grad-CAM — EfficientNet-B4 (top 8 pathologies)", fontsize=12)

    for idx, class_idx in enumerate(range(min(8, NUM_CLASSES))):
        cam = GradCAM(model=eff_model, target_layers=target_layers)
        grayscale_cam = cam(input_tensor=sample_image,
                            targets=[ClassifierOutputTarget(class_idx)])[0]

        # Denormalize image for display
        img_np = sample_images[0].permute(1, 2, 0).numpy()
        img_np = (img_np * np.array(STD) + np.array(MEAN)).clip(0, 1)

        cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        ax = axes[idx // 4][idx % 4]
        ax.imshow(cam_image)
        ax.set_title(CONFIG["pathology_labels"][class_idx], fontsize=8)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{CONFIG['results_dir']}/gradcam_efficientnet.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: gradcam_efficientnet.png")

except ImportError:
    print("pytorch-grad-cam not installed. Run: pip install pytorch-grad-cam")

# %% [markdown]
# ## Cell 16: Attention Map Visualization (ViT-B/16)

# %%
def get_vit_attention_map(model, image_tensor, device):
    """Extract CLS attention from last ViT block."""
    model.eval()
    attentions = []

    def hook_fn(module, input, output):
        # output shape: (B, heads, tokens, tokens)
        attentions.append(output.detach().cpu())

    hooks = []
    for block in model.blocks:
        hooks.append(block.attn.register_forward_hook(hook_fn))

    with torch.no_grad():
        _ = model(image_tensor.to(device))

    for h in hooks:
        h.remove()

    # Last layer, average heads, CLS token to all patches
    last_attn = attentions[-1][0].mean(0)  # (tokens, tokens)
    cls_attn  = last_attn[0, 1:]           # CLS → patches

    # Reshape to grid
    grid_size = int(cls_attn.shape[0] ** 0.5)
    attn_map  = cls_attn.reshape(grid_size, grid_size).numpy()
    return attn_map


if "vit_b16" in CONFIG["models"]:
    print("Loading best ViT-B/16 for attention visualization...")
    vit_model = get_model("vit_b16").to(device)
    vit_model.load_state_dict(torch.load(f"{CONFIG['save_dir']}/vit_b16_best.pth"))
    vit_model.eval()

    sample_images, _ = next(iter(val_loader))

    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    fig.suptitle("ViT-B/16 CLS Attention Maps (last layer)", fontsize=12)

    for i in range(8):
        attn = get_vit_attention_map(vit_model, sample_images[i:i+1], device)
        img  = sample_images[i].permute(1, 2, 0).numpy()
        img  = (img * np.array(STD) + np.array(MEAN)).clip(0, 1)

        ax = axes[i // 4][i % 4]
        ax.imshow(img)
        ax.imshow(attn, cmap='hot', alpha=0.5,
                  extent=[0, img.shape[1], img.shape[0], 0])
        ax.set_title(f"Sample {i+1}", fontsize=8)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{CONFIG['results_dir']}/attention_vit.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: attention_vit.png")

# %% [markdown]
# ## Cell 17: AUC-ROC Curves (per model, key pathologies)

# %%
KEY_PATHOLOGIES = ["Cardiomegaly", "Pleural Effusion", "Edema", "Atelectasis"]
KEY_IDX = [CONFIG["pathology_labels"].index(p) for p in KEY_PATHOLOGIES]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("AUC-ROC Curves — Key Pathologies (All Models)", fontsize=13, fontweight='bold')
model_colors = {"efficientnet_b4": "#2ecc71", "swin_tiny": "#3498db",
                "deit_small": "#e67e22", "vit_b16": "#e74c3c"}

# We need predictions stored — re-run evaluation on best checkpoints
stored_preds = {}
for mname in CONFIG["models"]:
    m = get_model(mname).to(device)
    m.load_state_dict(torch.load(f"{CONFIG['save_dir']}/{mname}_best.pth"))
    metrics = evaluate(m, val_loader, device)
    stored_preds[mname] = {"preds": metrics["preds"], "labels": metrics["labels"]}
    del m
    torch.cuda.empty_cache()

for ax_idx, (pname, pidx) in enumerate(zip(KEY_PATHOLOGIES, KEY_IDX)):
    ax = axes[ax_idx // 2][ax_idx % 2]
    for mname, data in stored_preds.items():
        try:
            fpr, tpr, _ = roc_curve(data["labels"][:, pidx], data["preds"][:, pidx])
            auc_score   = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=model_colors[mname],
                    label=f"{mname} (AUC={auc_score:.3f})", linewidth=2)
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_title(pname, fontweight='bold')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{CONFIG['results_dir']}/roc_curves.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: roc_curves.png")

# %% [markdown]
# ## Cell 18: Final Summary Table (Print & Save)

# %%
print("\n" + "="*80)
print("FINAL RESULTS SUMMARY — CheXpert Multi-Label Classification")
print("="*80)

summary_cols = ["model", "macro_auc", "macro_f1", "sensitivity", "specificity", "train_time_min"]
print(df_results[summary_cols].sort_values("macro_auc", ascending=False).to_string(index=False))

print("\nPer-Class AUC Table:")
print(df_heatmap.to_string())

# Save both to Excel for report
with pd.ExcelWriter(f"{CONFIG['results_dir']}/results_final.xlsx") as writer:
    df_results[summary_cols].to_excel(writer, sheet_name="Summary", index=False)
    df_heatmap.to_excel(writer, sheet_name="Per_Class_AUC")

print(f"\n✅ All results saved to: {CONFIG['results_dir']}/")
print("Files to send for report generation:")
print("  - results_final.xlsx")
print("  - all_results.json")
print("  - comparison_bar.png")
print("  - per_class_auc_heatmap.png")
print("  - training_curves.png")
print("  - roc_curves.png")
print("  - gradcam_efficientnet.png")
print("  - attention_vit.png")
