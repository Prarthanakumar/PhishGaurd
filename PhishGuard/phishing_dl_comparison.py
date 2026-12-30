"""
=============================================================================
  PhishGuard DL Comparison — 4 Deep Learning Models on dataset_full.csv
  Models: Multi-Branch DNN | CNN-LSTM | TabTransformer | ResNet Tabular
  Output: comparison_results/ folder with all plots + metrics JSON
=============================================================================
  Requirements: pip install torch scikit-learn matplotlib seaborn pandas numpy
  Run:          python phishing_dl_comparison.py
=============================================================================
"""

import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score
)

# ── Aesthetics ────────────────────────────────────────────────────────────────
PALETTE = {
    "bg":       "#0D1117",
    "panel":    "#161B22",
    "border":   "#30363D",
    "text":     "#E6EDF3",
    "muted":    "#8B949E",
    "DNN":      "#58A6FF",
    "CNN-LSTM": "#3FB950",
    "TabTrans": "#F78166",
    "ResNet":   "#D2A8FF",
    "accent":   "#FFD700",
}
MODEL_COLORS = [PALETTE["DNN"], PALETTE["CNN-LSTM"], PALETTE["TabTrans"], PALETTE["ResNet"]]
MODEL_NAMES  = ["Multi-Branch DNN", "CNN-LSTM", "TabTransformer", "ResNet Tabular"]

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["panel"],
    "axes.edgecolor":    PALETTE["border"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["muted"],
    "ytick.color":       PALETTE["muted"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["border"],
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "axes.titlesize":    12,
    "axes.titleweight":  "bold",
    "axes.titlecolor":   PALETTE["text"],
})

OUT_DIR = "comparison_results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS     = 30
BATCH_SIZE = 512
LR         = 1e-3
SEED       = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"[PhishGuard] Using device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("[1/6] Loading dataset...")
df = pd.read_csv("dataset_full.csv")
df = df.dropna()

TARGET = "phishing"
X = df.drop(columns=[TARGET]).values.astype(np.float32)
y = df[TARGET].values.astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=SEED, stratify=y_train
)

def to_tensor(arr): return torch.tensor(arr, dtype=torch.float32)

train_ds = TensorDataset(to_tensor(X_train), to_tensor(y_train))
val_ds   = TensorDataset(to_tensor(X_val),   to_tensor(y_val))
test_ds  = TensorDataset(to_tensor(X_test),  to_tensor(y_test))

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

N_FEATS = X.shape[1]  # 111

# Feature group boundaries (URL → domain → directory → file → params → network)
GROUPS = [
    list(range(0,  19)),   # URL-level     (19 feats)
    list(range(19, 39)),   # Domain-level  (20 feats)
    list(range(39, 58)),   # Directory     (19 feats)
    list(range(58, 77)),   # File          (19 feats)
    list(range(77, 99)),   # Params        (22 feats)
    list(range(99, 111)),  # Network/ext   (12 feats)
]

print(f"    Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}  Features={N_FEATS}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

# ── Helper ──────────────────────────────────────────────────────────────────
def block(in_d, out_d, dropout=0.3):
    return nn.Sequential(
        nn.Linear(in_d, out_d),
        nn.BatchNorm1d(out_d),
        nn.GELU(),
        nn.Dropout(dropout),
    )

# ── Model 1: Multi-Branch DNN ────────────────────────────────────────────────
class MultiBranchDNN(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(block(len(g), 64), block(64, 32))
            for g in groups
        ])
        self.groups = groups
        fused = 32 * len(groups)
        self.fusion = nn.Sequential(
            block(fused, 256),
            block(256, 128),
            block(128, 64),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        outs = [branch(x[:, g]) for branch, g in zip(self.branches, self.groups)]
        return self.fusion(torch.cat(outs, dim=1)).squeeze(1)


# ── Model 2: CNN-LSTM ────────────────────────────────────────────────────────
class CNNLSTM(nn.Module):
    def __init__(self, n_feats, seq_len=37, hidden=64):
        super().__init__()
        # Reshape 111 features → (3, 37) sequence
        self.seq_len = seq_len
        self.n_feats_padded = seq_len * 3
        self.pad = n_feats  # actual feature count

        self.conv = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True, num_layers=2, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        B = x.shape[0]
        # Pad to (B, 111) → (B, 3, 37)
        x_pad = F.pad(x, (0, self.seq_len * 3 - self.pad))
        x_3d  = x_pad.view(B, 3, self.seq_len)
        c     = self.conv(x_3d)               # (B, 64, 37)
        c     = c.permute(0, 2, 1)            # (B, 37, 64)
        out, (h, _) = self.lstm(c)
        h = torch.cat([h[-2], h[-1]], dim=1)  # bidirectional last hidden
        return self.head(h).squeeze(1)


# ── Model 3: TabTransformer ──────────────────────────────────────────────────
class TabTransformer(nn.Module):
    def __init__(self, n_feats, d_model=64, nhead=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token   = nn.Parameter(torch.randn(1, 1, d_model))
        self.norm        = nn.LayerNorm(d_model)
        self.head        = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        B = x.shape[0]
        tokens = self.input_proj(x.unsqueeze(-1))         # (B, F, d_model)
        cls    = self.cls_token.expand(B, -1, -1)         # (B, 1, d_model)
        tokens = torch.cat([cls, tokens], dim=1)          # (B, F+1, d_model)
        out    = self.transformer(tokens)                  # (B, F+1, d_model)
        cls_out= self.norm(out[:, 0])                     # CLS token
        return self.head(cls_out).squeeze(1)


# ── Model 4: ResNet Tabular ──────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class ResNetTabular(nn.Module):
    def __init__(self, n_feats, dim=256, n_blocks=6, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(n_feats, dim),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )
        self.blocks = nn.Sequential(*[ResidualBlock(dim, dropout) for _ in range(n_blocks)])
        self.head   = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_model(model, name):
    print(f"\n[Training] {name}...")
    model = model.to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}
    best_val_auc, best_state = 0.0, None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        # — Train —
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_ds)

        # — Validate —
        model.eval()
        v_loss, preds, trues = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                v_loss += loss_fn(logits, yb).item() * len(xb)
                preds.extend(torch.sigmoid(logits).cpu().numpy())
                trues.extend(yb.cpu().numpy())
        v_loss /= len(val_ds)
        preds, trues = np.array(preds), np.array(trues)
        v_acc  = accuracy_score(trues, preds > 0.5)
        v_auc  = roc_auc_score(trues, preds)

        sched.step()
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)
        history["val_auc"].append(v_auc)

        if v_auc > best_val_auc:
            best_val_auc = v_auc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{EPOCHS}  loss={tr_loss:.4f}  val_loss={v_loss:.4f}"
                  f"  val_acc={v_acc:.4f}  val_auc={v_auc:.4f}")

    # — Test —
    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            xb = xb.to(DEVICE)
            preds.extend(torch.sigmoid(model(xb)).cpu().numpy())
            trues.extend(yb.numpy())
    preds, trues = np.array(preds), np.array(trues)
    elapsed = time.time() - t0

    metrics = {
        "name":        name,
        "accuracy":    accuracy_score(trues, preds > 0.5),
        "precision":   precision_score(trues, preds > 0.5),
        "recall":      recall_score(trues, preds > 0.5),
        "f1":          f1_score(trues, preds > 0.5),
        "auc_roc":     roc_auc_score(trues, preds),
        "avg_precision": average_precision_score(trues, preds),
        "train_time":  elapsed,
        "params":      sum(p.numel() for p in model.parameters()),
    }
    fpr, tpr, _ = roc_curve(trues, preds)
    prec_c, rec_c, _ = precision_recall_curve(trues, preds)
    cm = confusion_matrix(trues, preds > 0.5)

    print(f"  ✓ Done in {elapsed:.1f}s  |  Test AUC={metrics['auc_roc']:.4f}"
          f"  F1={metrics['f1']:.4f}  Acc={metrics['accuracy']:.4f}")

    return metrics, history, fpr, tpr, prec_c, rec_c, cm


# ─────────────────────────────────────────────────────────────────────────────
# 4. RUN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6] Building & training all 4 models...")

models = [
    (MultiBranchDNN(GROUPS),             "Multi-Branch DNN"),
    (CNNLSTM(N_FEATS),                   "CNN-LSTM"),
    (TabTransformer(N_FEATS),            "TabTransformer"),
    (ResNetTabular(N_FEATS),             "ResNet Tabular"),
]

all_metrics, all_history, all_fpr, all_tpr = [], [], [], []
all_prec,    all_rec,    all_cm             = [], [], []

for model, name in models:
    m, h, fpr, tpr, prec_c, rec_c, cm = train_model(model, name)
    all_metrics.append(m)
    all_history.append(h)
    all_fpr.append(fpr);  all_tpr.append(tpr)
    all_prec.append(prec_c); all_rec.append(rec_c)
    all_cm.append(cm)

with open(f"{OUT_DIR}/metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)
print(f"\n[3/6] Metrics saved → {OUT_DIR}/metrics.json")


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTTING — 8 CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("[4/6] Generating plots...")

def savefig(name):
    p = f"{OUT_DIR}/{name}.png"
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"    Saved → {p}")


# ── (A) Metrics Bar Chart ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Performance Metrics — Test Set", fontsize=15, color=PALETTE["accent"], y=1.02)
fig.patch.set_facecolor(PALETTE["bg"])

metric_groups = [
    ("Accuracy / F1 / AUC-ROC", ["accuracy", "f1", "auc_roc"]),
    ("Precision & Recall",       ["precision", "recall"]),
    ("Avg Precision (PR-AUC)",   ["avg_precision"]),
]
for ax, (title, keys) in zip(axes, metric_groups):
    x  = np.arange(len(MODEL_NAMES))
    w  = 0.8 / len(keys)
    for i, key in enumerate(keys):
        vals = [m[key] for m in all_metrics]
        bars = ax.bar(x + i * w - (len(keys)-1)*w/2, vals, w * 0.9,
                      label=key.replace("_", " ").title(),
                      color=MODEL_COLORS, alpha=0.88, edgecolor=PALETTE["bg"], linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=7, color=PALETTE["text"])
    ax.set_title(title); ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in MODEL_NAMES], fontsize=8)
    ax.set_ylim(0.85, 1.02); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
savefig("01_metrics_bar")


# ── (B) ROC Curves ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(PALETTE["bg"])
ax.plot([0,1],[0,1], "--", color=PALETTE["muted"], lw=1, label="Random")
for i, (name, fpr, tpr) in enumerate(zip(MODEL_NAMES, all_fpr, all_tpr)):
    auc = all_metrics[i]["auc_roc"]
    ax.plot(fpr, tpr, color=MODEL_COLORS[i], lw=2, label=f"{name}  AUC={auc:.4f}")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models", color=PALETTE["accent"])
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); savefig("02_roc_curves")


# ── (C) Precision-Recall Curves ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(PALETTE["bg"])
for i, (name, prec_c, rec_c) in enumerate(zip(MODEL_NAMES, all_prec, all_rec)):
    ap = all_metrics[i]["avg_precision"]
    ax.plot(rec_c, prec_c, color=MODEL_COLORS[i], lw=2, label=f"{name}  AP={ap:.4f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves", color=PALETTE["accent"])
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); savefig("03_pr_curves")


# ── (D) Confusion Matrices ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
fig.suptitle("Confusion Matrices — Test Set", fontsize=14, color=PALETTE["accent"])
fig.patch.set_facecolor(PALETTE["bg"])
for ax, name, cm, col in zip(axes, MODEL_NAMES, all_cm, MODEL_COLORS):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cmap    = sns.light_palette(col, as_cmap=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap=cmap, ax=ax,
                xticklabels=["Legit","Phish"], yticklabels=["Legit","Phish"],
                linewidths=0.5, linecolor=PALETTE["bg"], annot_kws={"size": 10})
    # Raw counts
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c+0.5, r+0.72, f"({v:,})", ha="center", va="center",
                fontsize=7, color=PALETTE["muted"])
    ax.set_title(name, fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); savefig("04_confusion_matrices")


# ── (E) Training Loss Curves ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharey=False)
fig.suptitle("Training vs Validation Loss", fontsize=14, color=PALETTE["accent"])
fig.patch.set_facecolor(PALETTE["bg"])
for ax, name, h, col in zip(axes, MODEL_NAMES, all_history, MODEL_COLORS):
    ep = range(1, EPOCHS + 1)
    ax.plot(ep, h["train_loss"], color=col,         lw=2, label="Train")
    ax.plot(ep, h["val_loss"],   color=col, lw=1.5, ls="--", alpha=0.7, label="Val")
    ax.fill_between(ep, h["train_loss"], h["val_loss"],
                    alpha=0.1, color=col)
    ax.set_title(name, fontsize=10); ax.set_xlabel("Epoch"); ax.set_ylabel("BCE Loss")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); savefig("05_loss_curves")


# ── (F) Validation AUC Over Epochs ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(PALETTE["bg"])
ep = range(1, EPOCHS + 1)
for name, h, col in zip(MODEL_NAMES, all_history, MODEL_COLORS):
    ax.plot(ep, h["val_auc"], color=col, lw=2, label=name)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation AUC-ROC")
ax.set_title("Validation AUC Convergence", color=PALETTE["accent"])
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0.9, 1.0)
plt.tight_layout(); savefig("06_auc_convergence")


# ── (G) Radar Chart — Multi-Metric Overview ──────────────────────────────────
radar_keys   = ["accuracy", "precision", "recall", "f1", "auc_roc", "avg_precision"]
radar_labels = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC", "PR-AUC"]
N = len(radar_labels)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
fig.patch.set_facecolor(PALETTE["bg"])
ax.set_facecolor(PALETTE["panel"])
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
ax.set_ylim(0.85, 1.0)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(radar_labels, fontsize=10)
ax.tick_params(colors=PALETTE["text"])
for r in [0.88, 0.91, 0.94, 0.97, 1.0]:
    ax.plot(angles, [r]*len(angles), color=PALETTE["border"], lw=0.5)

for m, col, name in zip(all_metrics, MODEL_COLORS, MODEL_NAMES):
    vals = [m[k] for k in radar_keys] + [m[radar_keys[0]]]
    ax.plot(angles, vals, color=col, lw=2, label=name)
    ax.fill(angles, vals, color=col, alpha=0.08)

ax.set_title("Multi-Metric Radar", color=PALETTE["accent"], fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
plt.tight_layout(); savefig("07_radar_chart")


# ── (H) Model Size vs Performance Bubble Chart ───────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor(PALETTE["bg"])
for m, col, name in zip(all_metrics, MODEL_COLORS, MODEL_NAMES):
    size = m["params"] / 1000   # K params → bubble area
    ax.scatter(m["train_time"], m["auc_roc"], s=size*0.8,
               color=col, alpha=0.85, edgecolors="white", lw=1.2, label=name)
    ax.annotate(f"{name}\n({m['params']/1e3:.1f}K params)",
                (m["train_time"], m["auc_roc"]),
                textcoords="offset points", xytext=(10, -5),
                fontsize=8, color=col)
ax.set_xlabel("Training Time (s)"); ax.set_ylabel("Test AUC-ROC")
ax.set_title("Efficiency vs Performance\n(bubble size ∝ model parameters)",
             color=PALETTE["accent"])
ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); savefig("08_efficiency_bubble")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6] Final Summary")
print("=" * 80)
hdr = f"{'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'PR-AUC':>8} {'Params':>9}"
print(hdr); print("-" * 80)
for m in all_metrics:
    print(f"{m['name']:<22} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
          f"{m['recall']:>7.4f} {m['f1']:>7.4f} {m['auc_roc']:>7.4f} "
          f"{m['avg_precision']:>8.4f} {m['params']:>9,}")
print("=" * 80)

best = max(all_metrics, key=lambda x: x["auc_roc"])
print(f"\n🏆 Best model by AUC-ROC: {best['name']}  ({best['auc_roc']:.4f})")
print(f"\n[6/6] All outputs saved to → ./{OUT_DIR}/\n")
