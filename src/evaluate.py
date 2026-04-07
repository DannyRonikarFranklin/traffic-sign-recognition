"""
evaluate.py
-----------
Load a saved checkpoint and compute full evaluation metrics on the test set.

Outputs (saved to --output-dir):
  - classification_report.txt  : per-class precision / recall / F1
  - confusion_matrix.png       : seaborn heatmap
  - metrics_summary.json       : accuracy, macro-F1, top-3 worst classes

Run example
-----------
python src/evaluate.py \
    --model cnn \
    --checkpoint results/run_cnn/best_model.pt \
    --output-dir results/run_cnn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)

from dataset import get_dataloaders, CLASS_NAMES
from models import CNNBaseline, MobileNetTransfer


def evaluate(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ───────────────────────────────────────────────────────────
    if args.model == "cnn":
        model = CNNBaseline(num_classes=43, img_size=args.img_size)
    else:
        model = MobileNetTransfer(num_classes=43, pretrained=False, freeze_backbone=False)

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # ── Get test loader ───────────────────────────────────────────────────────
    loaders = get_dataloaders(data_root=args.data_root, img_size=args.img_size,
                               batch_size=128, augment=False)
    test_loader = loaders["test"]

    # ── Inference ────────────────────────────────────────────────────────────
    all_labels  = []
    all_preds   = []
    all_probs   = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy()

            all_labels.extend(labels.numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    # ── Metrics ───────────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        digits=3,
    )
    print(report)
    (out_dir / "classification_report.txt").write_text(report)

    top1_acc = (all_preds == all_labels).mean()
    top3_acc = top_k_accuracy_score(all_labels, all_probs, k=3)

    # Worst performing classes
    per_class_acc = []
    for c in range(43):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_acc.append((CLASS_NAMES[c], (all_preds[mask] == all_labels[mask]).mean()))
    worst3 = sorted(per_class_acc, key=lambda x: x[1])[:3]

    summary = {
        "top1_accuracy": round(float(top1_acc), 4),
        "top3_accuracy": round(float(top3_acc), 4),
        "top3_worst_classes": [{"class": n, "acc": round(float(a), 4)} for n, a in worst3],
    }
    print(json.dumps(summary, indent=2))
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2))

    # ── Confusion Matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    # Normalise by row to show per-class recall (avoids class-imbalance distortion)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cm_norm,
        ax=ax,
        cmap="Blues",
        xticklabels=[str(i) for i in range(43)],
        yticklabels=[str(i) for i in range(43)],
        linewidths=0.1,
    )
    ax.set_title(f"Normalised Confusion Matrix  ({args.model.upper()})\nTop-1 acc: {top1_acc:.3f}", fontsize=14)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"[evaluate] Confusion matrix saved to {out_dir}/confusion_matrix.png")

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained traffic sign classifier")
    p.add_argument("--model",       choices=["cnn", "mobilenet"], required=True)
    p.add_argument("--checkpoint",  required=True, help="Path to best_model.pt")
    p.add_argument("--data-root",   default="data/raw")
    p.add_argument("--img-size",    type=int, default=32)
    p.add_argument("--output-dir",  default="results/eval")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
