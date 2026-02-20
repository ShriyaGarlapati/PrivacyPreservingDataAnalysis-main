# Technical Report: Privacy-Preserving Optimizers for Image Classification

**Course:** CSCI 8960 — Privacy Preserving Data Analysis
**Institution:** University of Georgia
**Author:** Shriya Garlapati

---

## 1. Executive Summary

This project investigates the privatization of non-private deep learning optimizers (AdaGrad, RMSProp) for image classification on CIFAR-10 under formal differential privacy (DP) guarantees. The work combines multiple privacy-enhancing techniques — grouped gradient clipping, per-layer Gaussian noise injection, weight standardization, group normalization, and exponential moving average (EMA) — to train three model architectures (ResNet-20, WRN-16-4, EfficientNet-B0) while maintaining a strict privacy budget of (ε=3.0, δ=1e-5). The goal is to achieve state-of-the-art accuracy under these privacy constraints.

---

## 2. Problem Statement

Standard deep learning training memorizes individual training examples, making models vulnerable to membership inference and model inversion attacks. Differential privacy provides a mathematically rigorous framework for bounding information leakage, but introduces a fundamental privacy-utility tradeoff: adding noise to gradients degrades model accuracy.

**Objectives:**
1. Privatize AdaGrad and RMSProp optimizers with formal (ε, δ)-differential privacy
2. Evaluate privacy-utility tradeoffs across three model architectures
3. Compare noise addition strategies (constant vs. per-layer scaling)
4. Achieve competitive accuracy on CIFAR-10 under ε=3.0

---

## 3. Differential Privacy Background

### 3.1 Definition

A randomized mechanism M satisfies (ε, δ)-differential privacy if for all neighboring datasets D, D' (differing in one record) and all measurable sets S:

```
P[M(D) ∈ S] ≤ e^ε · P[M(D') ∈ S] + δ
```

- **ε (epsilon):** Privacy loss parameter. Lower ε = stronger privacy. This project targets **ε = 3.0**.
- **δ (delta):** Probability of privacy breach. Set to **1e-5** (< 1/N where N=50,000).

### 3.2 DP-SGD Framework

The project builds on the DP-SGD approach (Abadi et al., 2016):
1. **Per-sample gradient clipping:** Bound the influence of any single training example
2. **Gaussian noise addition:** Add calibrated noise to aggregated gradients
3. **Privacy accounting:** Track cumulative privacy loss across training steps

The Opacus library handles the DP accounting, computing the noise multiplier σ required to achieve the target (ε, δ) over the specified number of epochs and batch size.

---

## 4. Technology Stack

| Category | Technology |
|---|---|
| Deep Learning Framework | PyTorch 2.x |
| Privacy Library | Opacus 1.5.2 |
| Vision Utilities | TorchVision |
| Numerical Computing | NumPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Notebook Environment | Google Colab (GPU runtime) |
| Python Version | 3.10 |
| Hardware | CUDA GPU (via Colab) |

---

## 5. Project Structure

```
PrivacyPreservingDataAnalysis-main/
│
├── Resnet20 - DP - AdaGrad.ipynb        # ResNet-20 + AdaGrad + constant noise
├── Resnet20 - DP - RMSProp.ipynb        # ResNet-20 + RMSProp + per-layer noise
├── WRN-16-4-DP - AdaGrad.ipynb          # WRN-16-4 + AdaGrad + constant noise
├── WRN-16-4-DP-RMSProp.ipynb            # WRN-16-4 + RMSProp + per-layer noise
├── EfficientNet-DP-AdaGrad.ipynb        # EfficientNet-B0 + AdaGrad + constant noise
├── EfficientNet-DP-RMSProp.ipynb        # EfficientNet-B0 + RMSProp + per-layer noise
│
├── RESNET_20_Experiments_for_DP_SGD.ipynb   # Comprehensive ResNet-20 experiments
├── WRN_16_4_Experiments_for_DP_SGD.ipynb    # Comprehensive WRN-16-4 experiments
│
├── untitled1.ipynb                      # Quick test notebook
├── untitled2.ipynb                      # Quick test notebook
│
├── FinalReport (1).pdf                  # Course project report
└── README.md                            # Project documentation
```

### 5.1 Experiment Matrix

| Notebook | Model | Optimizer | Noise Strategy |
|---|---|---|---|
| Resnet20 - DP - AdaGrad | ResNet-20 | AdaGrad | Constant (σ=1.1) |
| Resnet20 - DP - RMSProp | ResNet-20 | RMSProp | Per-layer (σ=1.1/(l+1)) |
| WRN-16-4-DP - AdaGrad | WRN-16-4 | AdaGrad | Constant (σ=1.1) |
| WRN-16-4-DP-RMSProp | WRN-16-4 | RMSProp | Per-layer (σ=1.1/(l+1)) |
| EfficientNet-DP-AdaGrad | EfficientNet-B0 | AdaGrad | Constant (σ=1.1) |
| EfficientNet-DP-RMSProp | EfficientNet-B0 | RMSProp | Per-layer (σ=1.1/(l+1)) |

---

## 6. Model Architectures

### 6.1 ResNet-20 with Group Normalization (`ResNet20GN`)

A custom ResNet-20 adapted for differential privacy training:

```
Input (3 x 32 x 32)
  → WSConv2d(3, 16, 3x3) → GroupNorm(2, 16) → SiLU
  → Layer1: 3 × BasicBlockGN(16→32), stride=1     [32x32]
  → Layer2: 3 × BasicBlockGN(32→64), stride=2      [16x16]
  → Layer3: 3 × BasicBlockGN(64→128), stride=2     [8x8]
  → AvgPool2d(8) → Flatten → Linear(128, 10)
```

**BasicBlockGN:**
- WSConv2d → GroupNorm → SiLU → WSConv2d → GroupNorm → (+shortcut) → SiLU
- Skip connections with 1x1 WSConv2d when dimensions change

**Key DP Adaptations:**
- **GroupNorm** replaces BatchNorm (BatchNorm leaks information across samples in a batch)
- **WSConv2d** (Weight Standardization) normalizes conv weights for gradient stability
- **SiLU** activation (Sigmoid Linear Unit / Swish) instead of ReLU

### 6.2 Wide Residual Network WRN-16-4 (`WRN16_4_GN`)

A wider architecture with more parameters per layer:

```
Input (3 x 32 x 32)
  → WSConv2d(3, 16, 3x3) → GroupNorm(2, 16) → SiLU
  → Layer1: 3 × WideBasicGN(16→64), stride=1, dropout=0.3     [32x32]
  → Layer2: 3 × WideBasicGN(64→128), stride=2, dropout=0.3    [16x16]
  → Layer3: 3 × WideBasicGN(128→256), stride=2, dropout=0.3   [8x8]
  → AvgPool2d(8) → Flatten → Linear(256, 10)
```

**WideBasicGN:**
- WSConv2d → GroupNorm → SiLU → **Dropout(0.3)** → WSConv2d → GroupNorm → (+shortcut) → SiLU
- Width multiplier k=4 (channels: 64, 128, 256 vs standard 16, 32, 64)

### 6.3 EfficientNet-B0 (`EfficientNetForCIFAR10`)

Transfer learning from a pretrained EfficientNet-B0:

```python
class EfficientNetForCIFAR10(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.efficient_net = efficientnet_b0(pretrained=True)
        self.efficient_net.classifier[1] = nn.Linear(
            self.efficient_net.classifier[1].in_features, num_classes
        )
```

- Pretrained ImageNet weights provide strong feature extraction
- Only the classifier head is replaced for 10-class CIFAR-10
- `ModuleValidator.fix()` from Opacus automatically replaces incompatible layers (BatchNorm → GroupNorm)

---

## 7. Privacy-Preserving Techniques

### 7.1 Grouped Gradient Clipping

Instead of clipping the entire gradient vector, gradients are split into groups and each group is clipped independently:

```python
def GroupedGradClip(gradients, bound, groups):
    flat_grad = gradients.view(gradients.size(0), -1)
    grouped_grads = torch.chunk(flat_grad, groups, dim=1)
    clipped_grads = []
    for g in grouped_grads:
        grad_norm = torch.norm(g, dim=1, keepdim=True)
        clip_coef = torch.clamp(bound / (grad_norm + 1e-6), max=1.0)
        clipped_grads.append(g * clip_coef)
    return torch.cat(clipped_grads, dim=1).view_as(gradients)
```

**Parameters:**
- `bound = 1.0` — Maximum L2 norm per group
- `NUM_GROUPS = 40` — Number of groups per gradient tensor

**Benefit:** Grouped clipping preserves more gradient information than global clipping by allowing different parts of the gradient to have independent norms.

### 7.2 Gaussian Noise Addition

Two noise strategies are implemented:

**Strategy 1 — Constant Noise (AdaGrad notebooks):**
```python
noise = torch.normal(mean=0, std=NOISE_MULTIPLIER * bound, size=p.grad.shape, device=device)
p.grad = (p.grad + noise) / L
```
- Same noise scale σ=1.1 for all layers
- Simpler but may over-noise early layers

**Strategy 2 — Per-Layer Scaled Noise (RMSProp notebooks):**
```python
v = NOISE_MULTIPLIER / (l + 1)  # l = layer index (0-based)
noise = torch.normal(mean=0, std=v * bound, size=p.grad.shape, device=device)
p.grad = (p.grad + noise) / L
```
- Layer 0: σ = 1.1/1 = 1.1
- Layer 1: σ = 1.1/2 = 0.55
- Layer 5: σ = 1.1/6 ≈ 0.18
- Later layers get less noise, preserving task-specific gradients

**Normalization:** All gradients are divided by `L = 256` after noise addition.

### 7.3 Weight Standardization (`WSConv2d`)

Normalizes convolutional filter weights at each forward pass:

```python
class WSConv2d(nn.Conv2d):
    def forward(self, x):
        mean = self.weight.mean(dim=[1, 2, 3], keepdim=True)
        std = self.weight.std(dim=[1, 2, 3], keepdim=True) + 1e-5
        weight = (self.weight - mean) / std
        return F.conv2d(x, weight, self.bias, self.stride, self.padding, ...)
```

**Purpose:** Stabilizes gradient flow when using GroupNorm instead of BatchNorm. Reduces the sensitivity of the loss landscape to weight magnitude, which is critical when gradients are noisy from DP.

### 7.4 Group Normalization

Replaces BatchNorm in all architectures:

```python
nn.GroupNorm(num_groups=2, num_channels=planes)
```

**Why not BatchNorm?** BatchNorm computes mean/variance across the batch dimension, which creates dependencies between samples in a mini-batch. This violates the per-sample gradient isolation required by DP-SGD. GroupNorm normalizes within each sample independently (across groups of channels).

### 7.5 Exponential Moving Average (EMA)

Maintains a smoothed copy of model parameters for evaluation:

```python
class EMA:
    def __init__(self, model, decay=0.95):
        self.shadow[name] = param.data.clone()  # Initialize shadow params

    def update(self, model):
        new_average = 0.95 * shadow + 0.05 * param.data  # Exponential smoothing

    def apply_shadow(self, model):  # Swap in shadow params for evaluation
    def restore(self, model):       # Swap back original params for training
```

**Decay = 0.95** means shadow params are 95% old value + 5% new value. This smooths out the noise from DP gradient updates, producing more stable test-time predictions.

### 7.6 Opacus Privacy Engine

The Opacus library provides the formal DP infrastructure:

```python
privacy_engine = PrivacyEngine()
model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
    module=model,
    optimizer=optimizer,
    data_loader=train_loader,
    epochs=EPOCHS,
    target_epsilon=EPSILON,      # 3.0
    target_delta=DELTA,          # 1e-5
    max_grad_norm=MAX_GRAD_NORM  # 1.2 or 1.5
)
```

Opacus automatically:
- Wraps the model for per-sample gradient computation
- Calibrates the noise multiplier σ to achieve target (ε, δ)
- Tracks privacy budget consumption via Rényi Differential Privacy (RDP) accounting
- Reports current ε at any point during training

### 7.7 BatchMemoryManager

Bridges the gap between large virtual batches (for DP) and GPU memory constraints:

```python
with BatchMemoryManager(
    data_loader=train_loader,
    max_physical_batch_size=128,  # GPU can handle 128
    optimizer=optimizer
) as memory_safe_data_loader:
```

- **Virtual batch size = 4096:** Used for DP noise calibration and privacy accounting
- **Physical batch size = 128:** Actual batch processed on GPU at once
- Accumulates gradients across 4096/128 = 32 micro-batches before stepping

---

## 8. Training Configuration

### 8.1 Shared Hyperparameters

| Parameter | Value | Purpose |
|---|---|---|
| Epochs | 50 | Total training iterations |
| Virtual Batch Size | 4096 | DP accounting batch |
| Physical Batch Size | 128 | GPU memory batch |
| Learning Rate | 8e-4 | Optimizer step size |
| Target ε | 3.0 | Privacy budget |
| Target δ | 1e-5 | Privacy failure probability |
| Noise Multiplier (base) | 1.1 | Gaussian noise scale |
| Clipping Bound | 1.0 | Per-group gradient norm bound |
| Num Groups | 40 | Grouped gradient clipping groups |
| L (normalization) | 256 | Gradient normalization divisor |
| EMA Decay | 0.95 | Parameter averaging decay |
| Loss Function | CrossEntropyLoss | Multi-class classification |

### 8.2 Optimizer-Specific Parameters

**AdaGrad:**

| Parameter | Value |
|---|---|
| `MAX_GRAD_NORM` | 1.5 |
| Weight Decay | 1e-4 |
| Noise Strategy | Constant (σ=1.1 for all layers) |
| LR Scheduler | None |

**RMSProp:**

| Parameter | Value |
|---|---|
| `MAX_GRAD_NORM` | 1.2 |
| Momentum | 0.9 |
| Alpha | 0.99 |
| Noise Strategy | Per-layer scaled (σ=1.1/(l+1)) |
| LR Scheduler | CosineAnnealingLR (eta_min=9e-5) |

### 8.3 Data Pipeline

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465],  # CIFAR-10 mean
                         [0.2023, 0.1994, 0.2010])   # CIFAR-10 std
])
```

- **Dataset:** CIFAR-10 (50,000 train / 10,000 test, 32x32 RGB, 10 classes)
- **No data augmentation:** Keeps the pipeline simple and focused on optimizer behavior
- **Normalization:** Per-channel mean/std from the CIFAR-10 training set

---

## 9. Training Pipeline

### 9.1 Training Loop (per epoch)

```
1. Set model to train() mode
2. Initialize BatchMemoryManager (virtual=4096 → physical=128)
3. For each micro-batch:
   a. Forward pass: output = model(data)
   b. Compute CrossEntropyLoss
   c. Backward pass: loss.backward()
   d. For each parameter layer l:
      - Apply GroupedGradClip(grad, bound=1.0, groups=40)
      - Generate Gaussian noise (constant or per-layer scaled)
      - Set: grad = (clipped_grad + noise) / 256
   e. Optimizer step
   f. Update EMA shadow parameters
   g. Log loss and accuracy
4. Track privacy budget: epsilon = privacy_engine.get_epsilon(delta)
```

### 9.2 Evaluation (per epoch)

```
1. Apply EMA shadow parameters to model
2. Set model to eval() mode
3. Disable gradients (torch.no_grad())
4. For each test batch:
   a. Forward pass
   b. Compute loss and accuracy
5. Restore original parameters for next training epoch
```

### 9.3 Post-Training

- Plot: Test Accuracy vs. Epsilon (privacy-utility tradeoff)
- Plot: Train and Test Accuracy vs. Epochs (convergence curves)
- Export all metrics to Excel (epoch, train/test accuracy, train/test loss, epsilon)

---

## 10. Evaluation Metrics

| Metric | Description |
|---|---|
| Train Accuracy | Percentage correct on training batches (per epoch average) |
| Test Accuracy | Percentage correct on 10,000 test images (with EMA) |
| Train Loss | Average CrossEntropyLoss on training batches |
| Test Loss | Average CrossEntropyLoss on test set |
| Epsilon (ε) | Cumulative privacy budget consumed |
| Privacy-Utility Curve | Test accuracy plotted against epsilon consumption |

---

## 11. Visualizations Generated

Each notebook produces two standard plots:

1. **Test Accuracy vs. Epsilon:** Shows the privacy-utility tradeoff — how accuracy improves as more privacy budget is spent. Ideally, high accuracy is achieved at low ε.

2. **Train and Test Accuracy vs. Epochs:** Standard convergence plot showing both training and test accuracy over 50 epochs. Reveals overfitting, underfitting, and the impact of DP noise on convergence speed.

Additionally, all metrics are exported to Excel files for cross-experiment comparison:
- `metrics_data.xlsx` (ResNet-20 + AdaGrad)
- `metrics_datares.xlsx` (ResNet-20 + RMSProp)
- `metrics_dataadawran.xlsx` (WRN-16-4 + AdaGrad)
- `metrics_dataadaeff.xlsx` (EfficientNet + AdaGrad)

---

## 12. Design Decisions and Rationale

| Decision | Alternative | Rationale |
|---|---|---|
| GroupNorm over BatchNorm | LayerNorm, InstanceNorm | GroupNorm is DP-compatible and works well with small effective batch sizes |
| WSConv2d | Standard Conv2d | Stabilizes gradient flow under noise; reduces sensitivity to weight scale |
| SiLU activation | ReLU, GELU | Smoother gradient landscape benefits noisy DP training |
| EMA (decay=0.95) | No averaging | Smooths noisy parameter updates; improves test accuracy without extra privacy cost |
| Virtual batch 4096 | Smaller batch | Larger batches improve DP-SGD convergence (noise averages out per-sample) |
| Per-layer noise (RMSProp) | Constant noise | Later layers need less noise; preserves task-specific features |
| Grouped clipping (40 groups) | Global clipping | Preserves more gradient signal by allowing independent group norms |
| No data augmentation | RandAugment, CutOut | Isolates optimizer/model effects; augmentation adds complexity to DP analysis |

---

## 13. Key Algorithms Summary

### 13.1 Grouped Gradient Clipping

```
Input: gradient tensor G, bound C, num_groups K
1. Flatten G to 2D: (batch, features)
2. Split into K groups along feature dimension
3. For each group g_k:
   a. Compute norm: ||g_k||_2
   b. Compute clip coefficient: min(C / ||g_k||_2, 1.0)
   c. Scale: g_k = g_k × clip_coef
4. Concatenate groups and reshape to original dimensions
Output: Clipped gradient tensor
```

### 13.2 Per-Layer Noise Injection

```
Input: clipped gradient G_l for layer l, noise_multiplier σ, bound C, normalization L
1. Compute per-layer scale: v = σ / (l + 1)
2. Sample noise: N ~ Normal(0, v × C)
3. Apply: G_l = (G_l + N) / L
Output: Privatized gradient
```

### 13.3 Exponential Moving Average

```
Input: model parameters θ, shadow parameters θ̃, decay α
For each parameter:
  θ̃ = α × θ̃ + (1 - α) × θ
At evaluation:
  Swap θ ↔ θ̃, evaluate, then swap back
```

---

## 14. Relationship to Prior Work

| Technique | Origin | Application in This Project |
|---|---|---|
| DP-SGD | Abadi et al., 2016 | Foundation for privatized training |
| Weight Standardization | Qiao et al., 2019 | Applied to all Conv layers for gradient stability |
| Group Normalization | Wu & He, 2018 | Replaces BatchNorm for DP compatibility |
| Grouped Gradient Clipping | De et al., 2022 | Improved gradient signal preservation |
| EMA | Polyak & Juditsky, 1992 | Smooths noisy DP updates |
| Opacus | Meta AI | DP accounting and per-sample gradient computation |

---

## 15. Limitations and Future Work

### 15.1 Current Limitations

1. **No data augmentation:** Modern DP training benefits from augmentation multiplicity
2. **Fixed privacy budget:** Only ε=3.0 tested; no sweep across ε values
3. **Single dataset:** Only CIFAR-10 evaluated; no CIFAR-100 or ImageNet
4. **No DP-SGD baseline comparison:** Missing direct comparison with standard DP-SGD
5. **No hyperparameter search:** Fixed hyperparameters without systematic tuning
6. **Colab execution:** No reproducibility guarantee across sessions

### 15.2 Future Directions

1. **Augmentation Multiplicity:** Apply data augmentation to effectively increase dataset size under DP
2. **ε Sweep:** Evaluate across ε = {1, 2, 3, 5, 8, ∞} to characterize full tradeoff curve
3. **Larger Datasets:** Scale to CIFAR-100 and ImageNet
4. **DP-Adam:** Extend to Adam optimizer with adaptive noise
5. **Pre-trained Feature Extraction:** Use frozen pretrained backbones with only classifier training under DP
6. **Formal Privacy Composition:** Analyze total privacy cost including the per-layer noise alongside Opacus accounting

---

## 16. Conclusion

This project demonstrates that non-private optimizers (AdaGrad, RMSProp) can be effectively privatized for image classification through a combination of grouped gradient clipping, calibrated noise injection, weight standardization, group normalization, and exponential moving averaging. The per-layer noise scaling strategy used with RMSProp provides a principled way to allocate noise based on layer depth, while the EMA smoothing recovers accuracy lost to gradient noise without additional privacy cost. The framework is general-purpose and can be applied to any optimizer-model combination where formal differential privacy guarantees are required.
