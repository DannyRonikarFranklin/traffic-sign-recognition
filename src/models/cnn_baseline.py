"""
cnn_baseline.py
---------------
Custom CNN baseline — trained from scratch on GTSRB.

Architecture rationale (interview-ready)
-----------------------------------------
- Three convolutional blocks with BatchNorm + MaxPool give progressively
  richer spatial features while halving spatial resolution each block.
- BatchNormalization after each conv stabilises gradients and acts as a
  mild regulariser, reducing the need for aggressive dropout.
- A single FC hidden layer (256 units) keeps parameter count low (~1.2 M),
  making this model comparable to MobileNetV2 in inference time on CPU.
- Dropout(0.4) before the classifier reduces co-adaptation of neurons and
  helps bridge the gap to the transfer-learning baseline.

This model sets the minimum bar: if MobileNetV2 can't clearly beat it, the
pretrained features aren't adding much value for this task.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, pool: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNBaseline(nn.Module):
    """
    Lightweight CNN trained from scratch on GTSRB.

    Input  : (B, 3, H, W) – typically (B, 3, 32, 32)
    Output : (B, num_classes) logits

    Parameters
    ----------
    num_classes : int
        Number of target classes (43 for GTSRB).
    img_size : int
        Spatial size of input images (assumed square).
    dropout : float
        Dropout rate before the final classifier head.
    """

    def __init__(
        self,
        num_classes: int = 43,
        img_size: int = 32,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3,  32),   # 32×32 → 16×16
            ConvBlock(32, 64),   # 16×16 →  8×8
            ConvBlock(64, 128),  #  8×8  →  4×4
        )

        # Compute flattened size dynamically so img_size can be changed easily
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            flat  = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    @staticmethod
    def param_count(model: "CNNBaseline") -> str:
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return f"{total / 1e6:.2f} M parameters"
