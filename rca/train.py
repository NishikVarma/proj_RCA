"""
train.py
--------
Trains the MLP classifier on sentence embeddings of complaint text.

Usage
-----
    python -m rca.train --csv data/complaints.csv --epochs 20

The trained model weights and label encoder are saved to models/.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from rca.preprocess import load_and_prepare, load_dataframe
from rca.embedder import embed_texts

# ── Paths ─────────────────────────────────────────────────────────────────────
MODELS_DIR   = Path("models")
WEIGHTS_PATH = MODELS_DIR / "mlp_weights.pt"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
CONFIG_PATH  = MODELS_DIR / "model_config.json"


# ── MLP Architecture ──────────────────────────────────────────────────────────
class ComplaintMLP(nn.Module):
    """3-layer MLP:  768 → 512 → 256 → num_classes"""

    def __init__(self, input_dim: int = 768, num_classes: int = 20, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Training loop ─────────────────────────────────────────────────────────────
def train(
    csv_path: str,
    text_col: str,
    label_col: str,
    top_n_classes: int = 20,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    dropout: float = 0.3,
    embed_batch: int = 128,
    device: str | None = None,
) -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    # 1 ─ Load & clean data
    df = load_and_prepare(csv_path, text_col=text_col, label_col=label_col, top_n=top_n_classes)

    # 2 ─ Encode labels
    le = LabelEncoder()
    y  = le.fit_transform(df["label"])
    num_classes = len(le.classes_)
    print(f"[train] Classes ({num_classes}): {list(le.classes_)}")

    # 3 ─ Generate embeddings
    print("[train] Generating embeddings (this may take a while) …")
    X = embed_texts(
        df["cleaned_text"].tolist(),
        auto_summarise=False,       # skip summariser during bulk training
        batch_size=embed_batch,
        show_progress=True,
    )

    # 4 ─ Train / val split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # 5 ─ DataLoaders
    def make_loader(X_, y_, shuffle=True):
        ds = TensorDataset(
            torch.tensor(X_, dtype=torch.float32),
            torch.tensor(y_, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_loader  = make_loader(X_tr,  y_tr,  shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)

    # 6 ─ Model
    dev   = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ComplaintMLP(input_dim=768, num_classes=num_classes, dropout=dropout).to(dev)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.5)
    loss_fn = nn.CrossEntropyLoss()

    print(f"[train] Training on {dev}  |  {len(df):,} samples  |  {epochs} epochs")

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        # ── train
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(X_tr)

        # ── validate
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total

        sched.step()
        print(f"  Epoch {epoch:3d}/{epochs}  loss={tr_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), WEIGHTS_PATH)
            print(f"    ✓ Saved best model (val_acc={val_acc:.4f})")

    # 7 ─ Save label encoder & config
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    with open(CONFIG_PATH, "w") as f:
        json.dump({"num_classes": num_classes, "dropout": dropout}, f, indent=2)

    print(f"\n[train] Done.  Best val accuracy: {best_val_acc:.4f}")
    print(f"[train] Artefacts saved to {MODELS_DIR}/")


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the RCA MLP classifier")
    parser.add_argument("--csv",      required=True,         help="Path to complaints CSV")
    parser.add_argument("--text_col", required=True,         help="Column name for complaint text")
    parser.add_argument("--label_col",required=True,         help="Column name for department/label")
    parser.add_argument("--top_n",    type=int, default=20,  help="Top-N classes to keep")
    parser.add_argument("--epochs",   type=int, default=20,  help="Training epochs")
    parser.add_argument("--batch",    type=int, default=256, help="Batch size")
    parser.add_argument("--lr",       type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--dropout",  type=float, default=0.3,  help="Dropout rate")
    args = parser.parse_args()

    train(
        csv_path=args.csv,
        text_col=args.text_col,
        label_col=args.label_col,
        top_n_classes=args.top_n,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        dropout=args.dropout,
    )