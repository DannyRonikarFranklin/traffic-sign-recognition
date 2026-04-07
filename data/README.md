# Data

## GTSRB – German Traffic Sign Recognition Benchmark

The dataset is downloaded **automatically** on first run via `torchvision.datasets.GTSRB`.
No manual steps are required.

```bash
python src/train.py --model cnn   # triggers download on first run (~230 MB)
```

Files are saved to `data/raw/gtsrb/` and are excluded from version control
(see `.gitignore`) to keep the repository lightweight.

---

## Dataset Stats

| Split | Images | Classes |
|---|---|---|
| Train | 51 839 | 43 |
| Test | 12 630 | 43 |

## Class Imbalance

The training set is imbalanced: minority classes have ~210 samples,
majority classes have ~2 250 samples (~10× ratio).

Mitigation strategies used in this project:
- **Label smoothing** (`ε=0.1`) in the loss function
- **Data augmentation** (rotation, colour jitter, affine transforms)

## Citation

J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel,
*Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition*,
Neural Networks, 2012.
[DOI: 10.1016/j.neunet.2012.02.016](https://doi.org/10.1016/j.neunet.2012.02.016)
