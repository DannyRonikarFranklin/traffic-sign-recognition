"""
mobilenet_transfer.py
---------------------
MobileNetV2 with ImageNet-pretrained weights, fine-tuned on GTSRB.

Fine-tuning strategy (interview-ready)
----------------------------------------
Two-stage fine-tuning is used:

  Stage 1 – Frozen backbone (feature extraction):
    All MobileNetV2 layers are frozen; only the new classifier head is trained.
    This quickly warms up the head weights without corrupting pretrained features.
    Run for ~5 epochs with a higher LR (1e-3).

  Stage 2 – Full fine-tuning:
    The backbone is unfrozen and trained end-to-end with a much lower LR (1e-5)
    to gently adapt low-level features to the GTSRB colour/texture distribution.
    Run for ~10 epochs.

Why MobileNetV2?
  - Designed for mobile / edge devices (inverted residual blocks, depthwise
    separable convolutions) – fits the "mobile robot" constraint perfectly.
  - Only ~3.4 M parameters; fast inference on CPU/embedded GPU.
  - Widely available in torchvision with pretrained weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class MobileNetTransfer(nn.Module):
    """
    MobileNetV2 transfer-learning model for GTSRB.

    Parameters
    ----------
    num_classes : int
        Number of target classes (43 for GTSRB).
    pretrained : bool
        Load ImageNet-pretrained weights.
    freeze_backbone : bool
        If True, freeze all backbone layers (Stage 1 training).
        Call unfreeze_backbone() to switch to Stage 2.
    dropout : float
        Dropout rate in the classifier head.
    """

    def __init__(
        self,
        num_classes: int = 43,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        # Keep all feature layers; replace the classification head
        self.features = backbone.features

        # MobileNetV2's last conv output has 1280 channels
        in_features = backbone.classifier[1].in_features  # 1280

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

        if freeze_backbone:
            self.freeze_backbone()

    # ------------------------------------------------------------------
    # Fine-tuning helpers
    # ------------------------------------------------------------------
    def freeze_backbone(self) -> None:
        """Stage 1: freeze backbone, train head only."""
        for param in self.features.parameters():
            param.requires_grad = False
        print("[MobileNetTransfer] Backbone frozen – Stage 1 (head-only training)")

    def unfreeze_backbone(self) -> None:
        """Stage 2: unfreeze backbone for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True
        print("[MobileNetTransfer] Backbone unfrozen – Stage 2 (full fine-tuning)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    @staticmethod
    def param_count(model: "MobileNetTransfer") -> str:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in model.parameters())
        return f"{trainable / 1e6:.2f} M trainable / {total / 1e6:.2f} M total"
