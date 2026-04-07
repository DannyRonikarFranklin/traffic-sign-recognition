"""
train.py
--------
Training loop with CSV logging, LR scheduling, and early stopping.

Run examples
------------
# Train the CNN baseline:
python src/train.py --model cnn --epochs 30 --lr 1e-3

# Train MobileNetV2, Stage 1 then Stage 2 automatically:
python src/train.py --model mobilenet --epochs 15 --unfreeze-after 5 --lr 1e-3

# Reproducible run with a fixed seed:
python src/train.py --model cnn --seed 42 --output-dir results/run_01
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders
from models import CNNBaseline, MobileNetTransfer


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────
def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    phase: str = "train",
) -> dict[str, float]:
    is_train = phase == "train"
    model.train(is_train)

    total_loss = 0.0
    total_acc  = 0.0
    n_batches  = 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if is_train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping – stabilises training on GTSRB imbalanced classes
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item()
            total_acc  += accuracy(logits, labels)
            n_batches  += 1

    return {"loss": total_loss / n_batches, "acc": total_acc / n_batches}


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────
def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    loaders = get_dataloaders(
        data_root=args.data_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        augment=not args.no_augment,
        seed=args.seed,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    if args.model == "cnn":
        model = CNNBaseline(num_classes=43, img_size=args.img_size)
        print(f"[train] Model: CNN Baseline  |  {CNNBaseline.param_count(model)}")
    elif args.model == "mobilenet":
        model = MobileNetTransfer(
            num_classes=43,
            pretrained=not args.no_pretrain,
            freeze_backbone=True,
        )
        print(f"[train] Model: MobileNetV2   |  {MobileNetTransfer.param_count(model)}")
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model.to(device)

    # ── Loss & Optimiser ─────────────────────────────────────────────────────
    # CrossEntropyLoss with label_smoothing reduces overconfidence on the
    # imbalanced GTSRB classes (some classes have 10× more samples).
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Output directory ─────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.csv"

    best_val_acc = 0.0
    patience_counter = 0
    history: list[dict] = []

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()

            # Stage 2 unfreeze for MobileNet
            if args.model == "mobilenet" and args.unfreeze_after and epoch == args.unfreeze_after + 1:
                model.unfreeze_backbone()
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * 0.01  # much lower LR for backbone
                print(f"[train] Epoch {epoch}: switched to Stage 2 fine-tuning")

            train_m = run_epoch(model, loaders["train"], criterion, optimizer, device, "train")
            val_m   = run_epoch(model, loaders["val"],   criterion, None,      device, "val")
            scheduler.step()

            row = {
                "epoch":      epoch,
                "train_loss": round(train_m["loss"], 4),
                "train_acc":  round(train_m["acc"],  4),
                "val_loss":   round(val_m["loss"],   4),
                "val_acc":    round(val_m["acc"],     4),
                "lr":         round(scheduler.get_last_lr()[0], 8),
            }
            writer.writerow(row)
            history.append(row)
            f.flush()

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:>3}/{args.epochs}  "
                f"train_loss={train_m['loss']:.4f}  train_acc={train_m['acc']:.4f}  "
                f"val_loss={val_m['loss']:.4f}  val_acc={val_m['acc']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Save best model
            if val_m["acc"] > best_val_acc:
                best_val_acc = val_m["acc"]
                patience_counter = 0
                torch.save(model.state_dict(), out_dir / "best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"[train] Early stopping at epoch {epoch} (patience={args.patience})")
                    break

    # Save run config for reproducibility
    config = vars(args)
    config["best_val_acc"] = round(best_val_acc, 4)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n[train] Finished. Best val acc: {best_val_acc:.4f}")
    print(f"[train] Artefacts saved to: {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a traffic sign classifier")
    p.add_argument("--model",           choices=["cnn", "mobilenet"], default="cnn")
    p.add_argument("--data-root",       default="data/raw")
    p.add_argument("--img-size",        type=int,   default=32)
    p.add_argument("--epochs",          type=int,   default=30)
    p.add_argument("--batch-size",      type=int,   default=64)
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--patience",        type=int,   default=7,
                   help="Early stopping patience (epochs without val improvement)")
    p.add_argument("--unfreeze-after",  type=int,   default=5,
                   help="Unfreeze MobileNet backbone after N epochs (Stage 2)")
    p.add_argument("--no-augment",      action="store_true")
    p.add_argument("--no-pretrain",     action="store_true",
                   help="Train MobileNetV2 from scratch (ablation baseline)")
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--output-dir",      default="results/default_run")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
