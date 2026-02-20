# Privacy-Preserving Optimizers for Image Classification

Privatizing non-private optimizers (AdaGrad, RMSProp) with differential privacy for CIFAR-10 image classification using grouped gradient clipping, weight standardization, and per-layer noise injection.

Developed as part of **CSCI 8960: Privacy Preserving Data Analysis** at the University of Georgia.

---

## Overview

This project trains deep learning models on CIFAR-10 under formal (ε, δ)-differential privacy guarantees. Standard optimizers are privatized by combining:

- **Grouped Gradient Clipping** — Splits gradients into 40 groups, clips each independently
- **Gaussian Noise Injection** — Constant or per-layer scaled noise addition
- **Weight Standardization (WSConv2d)** — Normalizes conv weights for gradient stability under noise
- **Group Normalization** — Replaces BatchNorm (which leaks cross-sample information)
- **Exponential Moving Average (EMA)** — Smooths noisy parameter updates for better evaluation

**Privacy Target:** ε = 3.0, δ = 1e-5

## Experiment Matrix

| Model | Optimizer | Noise Strategy | Notebook |
|---|---|---|---|
| ResNet-20 | AdaGrad | Constant (σ=1.1) | `Resnet20 - DP - AdaGrad.ipynb` |
| ResNet-20 | RMSProp | Per-layer (σ=1.1/(l+1)) | `Resnet20 - DP - RMSProp.ipynb` |
| WRN-16-4 | AdaGrad | Constant (σ=1.1) | `WRN-16-4-DP - AdaGrad.ipynb` |
| WRN-16-4 | RMSProp | Per-layer (σ=1.1/(l+1)) | `WRN-16-4-DP-RMSProp.ipynb` |
| EfficientNet-B0 | AdaGrad | Constant (σ=1.1) | `EfficientNet-DP-AdaGrad.ipynb` |
| EfficientNet-B0 | RMSProp | Per-layer (σ=1.1/(l+1)) | `EfficientNet-DP-RMSProp.ipynb` |

Additional comprehensive experiment notebooks:
- `RESNET_20_Experiments_for_DP_SGD.ipynb` — Extended ResNet-20 experiments
- `WRN_16_4_Experiments_for_DP_SGD.ipynb` — Extended WRN-16-4 experiments

## Model Architectures

### ResNet-20 (Custom DP-compatible)
- 3 residual layers (32→64→128 channels), 3 blocks each
- WSConv2d + GroupNorm + SiLU activations
- Skip connections with 1x1 convolutions

### WRN-16-4 (Wide Residual Network)
- Width multiplier k=4 (64→128→256 channels)
- Dropout(0.3) for regularization
- WSConv2d + GroupNorm + SiLU activations

### EfficientNet-B0 (Transfer Learning)
- Pretrained ImageNet backbone
- Classifier head replaced for 10-class CIFAR-10
- Opacus `ModuleValidator.fix()` replaces BatchNorm with GroupNorm

## Project Structure

```
PrivacyPreservingDataAnalysis-main/
├── Resnet20 - DP - AdaGrad.ipynb          # ResNet-20 + AdaGrad
├── Resnet20 - DP - RMSProp.ipynb          # ResNet-20 + RMSProp
├── WRN-16-4-DP - AdaGrad.ipynb            # WRN-16-4 + AdaGrad
├── WRN-16-4-DP-RMSProp.ipynb              # WRN-16-4 + RMSProp
├── EfficientNet-DP-AdaGrad.ipynb          # EfficientNet-B0 + AdaGrad
├── EfficientNet-DP-RMSProp.ipynb          # EfficientNet-B0 + RMSProp
├── RESNET_20_Experiments_for_DP_SGD.ipynb  # Extended ResNet-20 experiments
├── WRN_16_4_Experiments_for_DP_SGD.ipynb   # Extended WRN-16-4 experiments
├── FinalReport (1).pdf                     # Course project report
├── TECHNICAL_REPORT.md                     # Detailed technical documentation
└── README.md
```

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended; tested on Google Colab)

## Installation

```bash
pip install torch torchvision opacus numpy pandas matplotlib
```

Or run the notebooks on [Google Colab](https://colab.research.google.com/) where dependencies are pre-installed (only Opacus needs `!pip install opacus`).

## Usage

1. Open any notebook in Google Colab or Jupyter
2. Run all cells — the notebook will:
   - Download CIFAR-10 automatically
   - Build the model with DP-compatible layers
   - Attach the Opacus PrivacyEngine
   - Train for 50 epochs with privacy tracking
   - Plot accuracy vs. epsilon and accuracy vs. epochs
   - Export metrics to an Excel file

### Example: Run ResNet-20 with AdaGrad

```bash
# Open in Jupyter
jupyter notebook "Resnet20 - DP - AdaGrad.ipynb"
```

Or click the "Open in Colab" badge at the top of each notebook.

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 50 |
| Virtual Batch Size | 4096 (for DP accounting) |
| Physical Batch Size | 128 (GPU memory) |
| Learning Rate | 8e-4 |
| Privacy Budget (ε) | 3.0 |
| Privacy Parameter (δ) | 1e-5 |
| Gradient Clipping Bound | 1.0 (per group) |
| Number of Groups | 40 |
| EMA Decay | 0.95 |
| Noise Multiplier | 1.1 (base) |

### AdaGrad-specific
- Weight decay: 1e-4
- Max grad norm: 1.5
- Constant noise: σ = 1.1 for all layers

### RMSProp-specific
- Momentum: 0.9, Alpha: 0.99
- Max grad norm: 1.2
- Per-layer noise: σ = 1.1/(l+1) where l = layer index
- LR scheduler: CosineAnnealingLR (eta_min=9e-5)

## Key Techniques

### Grouped Gradient Clipping
Gradients are split into 40 groups and each group is clipped independently to bound=1.0. This preserves more gradient signal than global clipping.

### Per-Layer Noise Scaling (RMSProp)
Early layers (generic features) receive more noise; later layers (task-specific features) receive less. Noise scale for layer l: σ/(l+1).

### Weight Standardization
Conv weights are normalized at each forward pass: `W_normalized = (W - mean) / std`. This stabilizes training when using GroupNorm under noisy DP gradients.

### Exponential Moving Average
Shadow parameters are maintained as: `shadow = 0.95 * shadow + 0.05 * current`. EMA parameters are used for evaluation, smoothing out DP noise without additional privacy cost.

## Output

Each notebook generates:
- **Test Accuracy vs. Epsilon plot** — Privacy-utility tradeoff curve
- **Train/Test Accuracy vs. Epochs plot** — Convergence visualization
- **Excel file** — Per-epoch metrics (accuracy, loss, epsilon) for cross-experiment analysis

## Technologies

- [PyTorch](https://pytorch.org/) — Deep learning framework
- [Opacus](https://opacus.ai/) — Differential privacy for PyTorch (Meta AI)
- [TorchVision](https://pytorch.org/vision/) — CIFAR-10 dataset and pretrained models
- [Matplotlib](https://matplotlib.org/) — Visualization
- [Pandas](https://pandas.pydata.org/) — Data export to Excel
- [NumPy](https://numpy.org/) — Numerical computing

## References

- Abadi et al. (2016) — "Deep Learning with Differential Privacy" (DP-SGD)
- De et al. (2022) — "Unlocking High-Accuracy Differentially Private Image Classification through Scale"
- Qiao et al. (2019) — "Micro-Batch Training with Batch-Channel Normalization and Weight Standardization"
- Wu & He (2018) — "Group Normalization"

## License

This project was developed for academic purposes as part of coursework at the University of Georgia.
