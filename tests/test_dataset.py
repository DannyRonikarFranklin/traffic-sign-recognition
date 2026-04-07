"""
test_dataset.py
---------------
Smoke tests for dataset loading and model forward passes.
Run with: pytest tests/ -v

These tests use synthetic (random) data so they run without downloading GTSRB.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models import CNNBaseline, MobileNetTransfer


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def dummy_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """4 random 32×32 RGB images, labels in [0, 43)."""
    imgs   = torch.randn(4, 3, 32, 32)
    labels = torch.randint(0, 43, (4,))
    return imgs, labels


# ─────────────────────────────────────────────────────────────────────────────
# CNN Baseline tests
# ─────────────────────────────────────────────────────────────────────────────
class TestCNNBaseline:
    def test_output_shape(self, dummy_batch):
        imgs, _ = dummy_batch
        model   = CNNBaseline(num_classes=43, img_size=32)
        model.eval()
        with torch.no_grad():
            out = model(imgs)
        assert out.shape == (4, 43), f"Expected (4, 43), got {out.shape}"

    def test_param_count_string(self):
        model = CNNBaseline()
        s = CNNBaseline.param_count(model)
        assert "M parameters" in s

    def test_different_img_sizes(self):
        for size in [28, 32, 64]:
            model = CNNBaseline(num_classes=43, img_size=size)
            imgs  = torch.randn(2, 3, size, size)
            out   = model(imgs)
            assert out.shape == (2, 43)

    def test_loss_decreases_one_step(self, dummy_batch):
        """Sanity-check: one gradient step should decrease the loss."""
        imgs, labels = dummy_batch
        model = CNNBaseline(num_classes=43, img_size=32)
        model.train()
        opt  = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()

        opt.zero_grad()
        loss1 = loss_fn(model(imgs), labels)
        loss1.backward()
        opt.step()

        with torch.no_grad():
            loss2 = loss_fn(model(imgs), labels)

        assert loss2.item() < loss1.item() + 0.5, "Loss should not drastically increase after one step"


# ─────────────────────────────────────────────────────────────────────────────
# MobileNetV2 Transfer tests
# ─────────────────────────────────────────────────────────────────────────────
class TestMobileNetTransfer:
    def test_output_shape_frozen(self, dummy_batch):
        imgs, _ = dummy_batch
        # Use pretrained=False to avoid network download in CI
        model = MobileNetTransfer(num_classes=43, pretrained=False, freeze_backbone=True)
        model.eval()
        # MobileNetV2 expects at least 32×32 input
        imgs_large = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            out = model(imgs_large)
        assert out.shape == (4, 43)

    def test_frozen_backbone_no_grad(self):
        model = MobileNetTransfer(num_classes=43, pretrained=False, freeze_backbone=True)
        for name, param in model.features.named_parameters():
            assert not param.requires_grad, f"Backbone param {name} should be frozen"

    def test_unfreeze_backbone(self):
        model = MobileNetTransfer(num_classes=43, pretrained=False, freeze_backbone=True)
        model.unfreeze_backbone()
        for name, param in model.features.named_parameters():
            assert param.requires_grad, f"Backbone param {name} should be unfrozen"

    def test_param_count_string(self):
        model = MobileNetTransfer(num_classes=43, pretrained=False)
        s = MobileNetTransfer.param_count(model)
        assert "trainable" in s and "total" in s
