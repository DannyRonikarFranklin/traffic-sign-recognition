# Experiment Plan: Traffic Sign Recognition for Mobile Robots

## Research Question

> "Can a lightweight CNN accurately recognise German traffic signs in real-time
> on a mobile robot navigating urban environments, and does ImageNet transfer
> learning provide a meaningful advantage over a from-scratch baseline?"

---

## Dataset

| Property | Value |
|---|---|
| Name | GTSRB (German Traffic Sign Recognition Benchmark) |
| Classes | 43 |
| Train images | ~51 839 (split: ~44 000 train / ~7 800 val) |
| Test images | ~12 630 |
| Image size (used) | 32 × 32 px (robot-compute friendly) |
| Source | `torchvision.datasets.GTSRB` (auto-download) |

**Class imbalance note:** Classes range from ~210 samples (class 0) to ~2 250
samples (class 2). Mitigated with label smoothing (`ε=0.1`) and data augmentation.

---

## Experiments

### Experiment 1 — CNN Baseline (from scratch)
| Hyperparameter | Value | Rationale |
|---|---|---|
| Architecture | 3×ConvBlock (32→64→128 ch) + FC-256 | Simple, debuggable |
| Input size | 32×32 | Fast inference on CPU |
| Optimiser | Adam, lr=1e-3, wd=1e-4 | Robust default |
| Scheduler | CosineAnnealingLR | Smooth LR decay |
| Loss | CrossEntropy + label smoothing 0.1 | Handles class imbalance |
| Augmentation | RandomRotation(15°), ColorJitter, RandomAffine | Simulates real-world capture variance |
| Epochs | 30 (early stopping, patience=7) | Until convergence |
| Config | `configs/baseline.yaml` | |

**Expected outcome:** ~90–93% top-1 accuracy.

---

### Experiment 2 — MobileNetV2 Transfer Learning
| Hyperparameter | Value | Rationale |
|---|---|---|
| Architecture | MobileNetV2 backbone + custom head | Edge-device optimised |
| Pretrained | ImageNet (IMAGENET1K_V1) | Rich visual features |
| Stage 1 LR | 1e-3 (backbone frozen, epochs 1–5) | Warm up head only |
| Stage 2 LR | 1e-5 (backbone unfrozen, epochs 6–15) | Fine-tune gently |
| Dropout | 0.3 | Regularise head |
| Config | `configs/mobilenet.yaml` | |

**Expected outcome:** ~96–98% top-1 accuracy.

---

### Experiment 3 — Ablation: MobileNetV2 without pretraining
Run `configs/mobilenet.yaml` with `no_pretrain: true` to quantify how much
of the performance gain comes from the architecture vs. the pretrained weights.

**Expected outcome:** Drops ~3–5% vs. Experiment 2 → confirms pretraining value.

---

### Experiment 4 — Augmentation ablation on CNN Baseline
Run `configs/baseline.yaml` with `no_augment: true` to measure augmentation impact.

**Expected outcome:** ~2–4% accuracy drop without augmentation.

---

## Evaluation Protocol

All models are evaluated on the **held-out test set** (never seen during training).

| Metric | Why it matters |
|---|---|
| **Top-1 Accuracy** | Primary KPI: correct class on first guess |
| **Top-3 Accuracy** | Secondary: useful if robot can hedge on ambiguous signs |
| **Macro F1** | Accounts for class imbalance; more honest than accuracy alone |
| **Per-class Recall** | Identifies safety-critical failures (e.g. "Stop" sign miss) |
| **Confusion Matrix** | Reveals systematic confusions (e.g. similar speed limit signs) |
| **Grad-CAM** | Qualitative: does the model attend to the sign, not background? |
| **Inference time (ms/img)** | Real-time constraint: must be <50 ms on CPU for 20 Hz perception |

---

## Results Tracking

| Run | Model | Val Acc | Test Acc | Macro F1 | Checkpoint |
|---|---|---|---|---|---|
| run_cnn_baseline | CNN (scratch) | TBD | TBD | TBD | `results/run_cnn_baseline/best_model.pt` |
| run_mobilenet | MobileNetV2 (pretrained) | TBD | TBD | TBD | `results/run_mobilenet/best_model.pt` |
| run_mobilenet_scratch | MobileNetV2 (no pretrain) | TBD | TBD | TBD | `results/run_mobilenet_scratch/best_model.pt` |
| run_cnn_noaug | CNN (no augment) | TBD | TBD | TBD | `results/run_cnn_noaug/best_model.pt` |

---

## Shortlist of Next Improvements

After completing the four experiments above, these are the highest-value next steps:

1. **Larger input resolution (64×64 or 96×96)**
   Fine-grained features (digits on speed limit signs) may be lost at 32×32.
   Profile inference time to check if this breaks real-time constraints.

2. **YOLOv8-nano detection (not just classification)**
   The real robot task is *detect + classify* simultaneously. Add bounding-box
   supervision using the GTSRB Detection subset or BDD100K.

3. **Quantisation-aware training (QAT)**
   Export the best model to ONNX, quantise to INT8, and benchmark on a
   Raspberry Pi 4 / Jetson Nano to validate the "mobile robot" claim.

4. **Class-weighted sampling (WeightedRandomSampler)**
   Replace label smoothing with explicit oversampling of minority classes;
   compare macro F1 to see if it handles imbalance better.

5. **TensorBoard / MLflow integration**
   Replace CSV logging with a proper experiment tracker for interactive
   loss curves and run comparison.

6. **Deploy as ROS2 node**
   Wrap `evaluate.py` into a ROS2 publisher that subscribes to a camera
   topic, runs inference, and publishes the predicted sign label — closing
   the loop from research to deployment.

7. **Confidence calibration**
   Use temperature scaling on the validation set so the model's output
   probabilities are well-calibrated; important for safe decision-making.

---

## Interview Defence Cheat Sheet

| Question | Answer |
|---|---|
| Why GTSRB? | Real-world dataset with realistic lighting/blur, direct relevance to autonomous driving in Germany (my university context). |
| Why 32×32? | Robot-compute constraint: matches CIFAR, keeps inference <10 ms on CPU while retaining shape features. Tested with 64×64 in Improvement #1. |
| Why label smoothing? | GTSRB has ~10× class imbalance; smoothing prevents the model from becoming overconfident on majority classes. |
| Why two-stage fine-tuning? | Frozen backbone (Stage 1) prevents overwriting good ImageNet features before the head is stable. Stage 2 gently adapts low-level features to GTSRB colours. |
| Why Grad-CAM? | Explainability matters in safety-critical systems; it lets me verify the model attends to the sign region, not background artefacts. |
| Why Macro F1 and not just Accuracy? | Safety-critical classes (Stop, No-entry) are rare but critical. Macro F1 weights all classes equally and would flag a model that ignores rare classes. |
