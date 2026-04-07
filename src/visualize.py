"""
visualize.py
------------
Grad-CAM visualisation – see what spatial regions the model attends to
when predicting a traffic sign class.

Grad-CAM produces a heatmap by:
  1. Computing gradients of the target class score w.r.t. the last conv layer.
  2. Globally averaging those gradients (channel-wise).
  3. Weighting the activation maps by those averaged gradients.
  4. ReLU + upsampling → overlay on original image.

Why Grad-CAM matters for a robotics interview:
  "It lets us verify the model focuses on the sign shape/symbol rather than
   background clutter – critical for reliable perception in the wild."

Run example
-----------
python src/visualize.py \
    --model cnn \
    --checkpoint results/run_cnn/best_model.pt \
    --n-samples 10 \
    --output-dir results/gradcam
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms

from dataset import get_dataloaders, CLASS_NAMES
from models import CNNBaseline, MobileNetTransfer


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM implementation (hook-based, works for any CNN)
# ─────────────────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Pool gradients over spatial dimensions
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam.squeeze().cpu().numpy()


def get_target_layer(model, model_name: str) -> torch.nn.Module:
    """Return the last conv layer for each architecture."""
    if model_name == "cnn":
        # Last ConvBlock in CNNBaseline.features
        return model.features[-1].block[0]
    else:
        # Last depthwise conv in MobileNetV2 features
        return model.features[-1][0]


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────
def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Reverse GTSRB normalisation for display."""
    mean = torch.tensor([0.3337, 0.3064, 0.3171]).view(3, 1, 1)
    std  = torch.tensor([0.2672, 0.2564, 0.2629]).view(3, 1, 1)
    img  = tensor.cpu() * std + mean
    img  = img.permute(1, 2, 0).clamp(0, 1).numpy()
    return img


def visualize_gradcam(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "cnn":
        model = CNNBaseline(num_classes=43, img_size=args.img_size)
    else:
        model = MobileNetTransfer(num_classes=43, pretrained=False, freeze_backbone=False)

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device)

    target_layer = get_target_layer(model, args.model)
    grad_cam = GradCAM(model, target_layer)

    loaders = get_dataloaders(data_root=args.data_root, img_size=args.img_size,
                               batch_size=1, augment=False)
    test_loader = loaders["test"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    collected = 0
    fig, axes = plt.subplots(args.n_samples, 3, figsize=(9, 3 * args.n_samples))

    for imgs, labels in test_loader:
        if collected >= args.n_samples:
            break

        imgs = imgs.to(device)
        imgs.requires_grad_(True)

        cam = grad_cam(imgs)
        pred_idx = model(imgs).argmax(dim=1).item()
        true_idx = labels.item()

        raw  = denormalize(imgs[0].detach())
        # Upsample CAM to image size
        cam_up = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
        cam_up = F.interpolate(cam_up, size=(args.img_size, args.img_size), mode="bilinear", align_corners=False)
        cam_up = cam_up.squeeze().numpy()

        overlay = raw.copy()
        heatmap = plt.cm.jet(cam_up)[..., :3]
        overlay = (0.5 * raw + 0.5 * heatmap).clip(0, 1)

        ax = axes[collected]
        ax[0].imshow(raw)
        ax[0].set_title("Input", fontsize=8)
        ax[0].axis("off")

        ax[1].imshow(cam_up, cmap="jet")
        ax[1].set_title("Grad-CAM", fontsize=8)
        ax[1].axis("off")

        correct = pred_idx == true_idx
        color   = "green" if correct else "red"
        ax[2].imshow(overlay)
        ax[2].set_title(
            f"True: {CLASS_NAMES[true_idx][:15]}\nPred: {CLASS_NAMES[pred_idx][:15]}",
            fontsize=7, color=color
        )
        ax[2].axis("off")

        collected += 1

    plt.suptitle(f"Grad-CAM Visualisations – {args.model.upper()}", fontsize=12, y=1.01)
    plt.tight_layout()
    out_path = out_dir / f"gradcam_{args.model}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Grad-CAM saved to {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",       choices=["cnn", "mobilenet"], required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--data-root",   default="data/raw")
    p.add_argument("--img-size",    type=int, default=32)
    p.add_argument("--n-samples",   type=int, default=10)
    p.add_argument("--output-dir",  default="results/gradcam")
    return p.parse_args()


if __name__ == "__main__":
    visualize_gradcam(parse_args())
