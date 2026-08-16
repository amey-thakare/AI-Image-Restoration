# 🔬 AI-Based Restoration of Degraded Images for Semiconductor Inspection



**A U-Net deep learning pipeline that reconstructs 256×256 high-resolution images from 128×128 degraded semiconductor inspection inputs — achieving 27.38 dB PSNR and 0.7414 SSIM.**

[Overview](#-overview) • [Architecture](#-architecture) • [Results](#-results) • [Quick Start](#-quick-start) • [Repository Structure](#-repository-structure)

</div>

---

## 🧭 Overview

Semiconductor inspection systems require pristine, high-resolution imagery to reliably detect fine defects, patterns, and manufacturing anomalies at nanometer scales. Real-world imaging pipelines frequently introduce degradation — spatial resolution loss, shot noise, and sensor artifacts — that can obscure critical features and reduce detection accuracy.

**This project solves that problem** by training a U-Net image restoration network to:

- Remove noise and imaging artifacts from degraded sensor outputs
- Perform 2× super-resolution reconstruction (128×128 → 256×256)
- Preserve fine structural details critical for downstream defect analysis

### Problem Statement

```
Degraded Low-Resolution Input (128×128)
              │
              ▼
    ┌─────────────────────┐
    │   U-Net Restoration │
    │       Network       │
    └─────────────────────┘
              │
              ▼
Restored High-Resolution Output (256×256)
```

---

## 📊 Results

> Evaluated on a held-out 320-image validation split (10% of training data)

| Metric | Score |
|--------|-------|
| 🏆 **PSNR** | **27.3819 dB** |
| 🏆 **SSIM** | **0.7414** |
| 📉 **L1 Validation Loss** | **0.034590** |
| 📦 **Best Checkpoint Epoch** | **28 / 30** |
| ✅ **Test Set Coverage** | **400 / 400 images (0 failures)** |

### Test Set Verification

The full evaluation pipeline was validated on all 400 test images:

```
Input files  : 400
Output files : 400
Bad shape    : 0
Bad dtype    : 0
Bad range    : 0

✅ ALL OUTPUTS ARE VALID.
```

---

## 🧠 Architecture

### U-Net Encoder–Decoder with Skip Connections

The model uses a **U-Net architecture** — selected for its proven effectiveness at retaining fine spatial detail while learning high-level contextual representations. Skip connections between encoder and decoder stages allow low-level features (edges, textures, local structure) to bypass the bottleneck and directly inform reconstruction.

```
128×128 NoisyLR Input
         │
         ▼
  ┌─────────────────────────────────────────────────┐
  │               PREPROCESSING                     │
  │   float32 cast → clip [0,1] → 2× bilinear up   │
  └─────────────────────────────────────────────────┘
         │
         ▼ (256×256)
  ┌──────────────────────────────────────────────────────────────┐
  │                        ENCODER                               │
  │                                                              │
  │   DoubleConv(1 → 64)   ──────────────────────────────┐      │
  │         │ MaxPool                                     │ skip │
  │   DoubleConv(64 → 128) ─────────────────────────┐    │      │
  │         │ MaxPool                                │    │      │
  │   DoubleConv(128 → 256) ───────────────────┐    │    │      │
  │         │ MaxPool                           │    │    │      │
  │   DoubleConv(256 → 512) ──────────────┐    │    │    │      │
  │         │ MaxPool                     │    │    │    │      │
  └─────────────────────────────────────── │──── │──── │──── │──┘
                                           │    │    │    │
  ┌─────────────────────────────────────── │──── │──── │──── │──┐
  │               BOTTLENECK              │    │    │    │      │
  │         DoubleConv(512 → 1024)        │    │    │    │      │
  └─────────────────────────────────────── │──── │──── │──── │──┘
                                           │    │    │    │
  ┌──────────────────────────────────────────────────────────────┐
  │                        DECODER                               │
  │                                                              │
  │   TransposeConv + concat(skip) → DoubleConv(1024 → 512) ◄──┘│
  │   TransposeConv + concat(skip) → DoubleConv(512 → 256)  ◄──┘│
  │   TransposeConv + concat(skip) → DoubleConv(256 → 128)  ◄──┘│
  │   TransposeConv + concat(skip) → DoubleConv(128 → 64)   ◄──┘│
  └──────────────────────────────────────────────────────────────┘
         │
         ▼
  1×1 Conv → Sigmoid
         │
         ▼
256×256 Restored Output ∈ [0, 1]
```

### DoubleConv Block (used at every stage)

```
3×3 Conv → BatchNorm → ReLU → 3×3 Conv → BatchNorm → ReLU
```

Batch normalization stabilizes activations across the deep network. ReLU activations introduce nonlinearity. Two convolutions per stage increase the effective receptive field without additional pooling.

---

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net (custom) |
| Input → Output | 128×128 → 256×256 |
| Scale Factor | 2× |
| Batch Size | 8 |
| Epochs | 30 |
| Loss Function | L1 Loss |
| Optimizer | Adam |
| Initial Learning Rate | 1×10⁻⁴ |
| LR Scheduler | ReduceLROnPlateau |
| LR Reduction Factor | 0.5 |
| Scheduler Patience | 3 epochs |
| Output Activation | Sigmoid |
| Training GPU | NVIDIA Tesla T4 |

### Why L1 Loss?

L1 loss (Mean Absolute Error) was chosen over MSE because:
- It is less sensitive to large outlier pixel errors, which occur frequently in noisy semiconductor images
- It encourages sharp reconstruction without over-penalizing moderate deviations
- It directly corresponds to the scale of pixel-level reconstruction fidelity

### Learning Rate Scheduling

The Adam optimizer starts at `1×10⁻⁴`. A `ReduceLROnPlateau` scheduler halves the learning rate when validation loss fails to improve for 3 consecutive epochs, allowing the model to refine fine reconstruction details in later training stages.

---

## 📂 Dataset

The dataset consists of **paired** degraded-input / ground-truth-output `.npy` images.

```
dataset/
├── GT/           ← Ground truth 256×256 float32 images
│   ├── 000000.npy
│   └── ...
└── NoisyLR/      ← Degraded 128×128 float32 inputs
    ├── 000000.npy
    └── ...
```

| Split | Images |
|-------|-------:|
| Training | 2,880 |
| Validation | 320 |
| **Total (train+val)** | **3,200** |
| Test | 400 |

- Ground-truth images are pre-normalized to `[0, 1]`
- NoisyLR inputs may contain values slightly outside `[0, 1]` — these are clipped at preprocessing

---

## 🚀 Quick Start

### 1. Clone and Install

```bash
git clone <REPOSITORY_URL>
cd AI-Image-Restoration
pip install -r requirements.txt
```

**Requirements:**
```
numpy
torch
tqdm
scikit-image
```

### 2. Run Inference (Standalone)

The evaluation script runs **independently** — no training environment, no Google Drive, no notebooks required.

```bash
python evaluate.py \
    --input_dir /path/to/test/NoisyLR \
    --output_dir /path/to/restored_outputs
```

With explicit model path:

```bash
python evaluate.py \
    --input_dir /path/to/test/NoisyLR \
    --output_dir /path/to/restored_outputs \
    --model model/U_Net_Image_Restoration_Best.pth
```

The model defaults to `model/U_Net_Image_Restoration_Best.pth` if `--model` is omitted.

### 3. Train From Scratch

```bash
python train.py
```

Hardware auto-detection order: **CUDA → MPS → CPU**

Best checkpoint is automatically saved to:
```
model/U_Net_Image_Restoration_Best.pth
```

---

## 🗂️ Repository Structure

```
AI-Image-Restoration/
│
├── README.md                          ← This file
├── requirements.txt                   ← Python dependencies
├── train.py                           ← Full training pipeline
├── evaluate.py                        ← Standalone inference + validation script
│
├── model/
│   └── U_Net_Image_Restoration_Best.pth   ← Best checkpoint (Epoch 28)
│
├── notebooks/
│   └── AI_Image_Restoration.ipynb     ← Experimental training notebook
│
└── outputs/
    └── restored_test_outputs/         ← 400 restored test images
        ├── 000000.npy
        ├── 000001.npy
        └── ...
```

> **Note:** Raw training datasets are excluded from the repository.

---

## 🔍 Evaluation Pipeline (evaluate.py)

The standalone evaluator performs full inference **and** output validation in a single pass:

```
Input .npy images (128×128)
         │
         ▼
  Load + float32 cast
         │
         ▼
  Clip to [0, 1]
         │
         ▼
  U-Net inference
         │
         ▼
  Clip output to [0, 1]
         │
         ▼
  Save .npy (filename preserved)
         │
         ▼
  ┌────────────────────────────────┐
  │     Automatic Validation       │
  │  ✓ File count matches input    │
  │  ✓ Shape = (256, 256)         │
  │  ✓ dtype = float32            │
  │  ✓ Values ∈ [0, 1]            │
  └────────────────────────────────┘
```

Filenames are preserved exactly — `000123.npy` in → `000123.npy` out.

---

## 🔁 Reproducibility

The training script seeds all random state:

```python
random.seed(42)
numpy.random.seed(42)
torch.manual_seed(42)
```

Everything needed to reproduce the submission is in this repository:

| Artifact | Location |
|----------|----------|
| Training code | `train.py` |
| Experimental notebook | `notebooks/AI_Image_Restoration.ipynb` |
| Trained model | `model/U_Net_Image_Restoration_Best.pth` |
| Inference script | `evaluate.py` |
| Dependencies | `requirements.txt` |
| Restored test outputs | `outputs/restored_test_outputs/` |

---

## 💻 Hardware

| Stage | Hardware |
|-------|----------|
| Training | NVIDIA Tesla T4 (Google Colab) |
| Inference | Auto-detected: CUDA GPU → CPU fallback |

The evaluator selects the best available device automatically — no code changes needed across environments.

---

## 🔭 Future Directions

The U-Net baseline establishes a strong foundation. Several directions could improve performance further:

- **Residual / Dense connections** — reduce vanishing gradient effects in deeper networks
- **Attention gates** — focus reconstruction on semantically important regions
- **Perceptual / SSIM loss** — train directly toward structural quality metrics
- **Noise-aware conditioning** — pass an estimated noise map as auxiliary input
- **Test-time augmentation** — average predictions over flipped/rotated inputs
- **Modern SR architectures** — EDSR, RRDB, SwinIR for state-of-the-art super-resolution

---

## 📋 Conclusion

This project delivers a **complete, reproducible U-Net pipeline** for restoring degraded semiconductor inspection images:

| Capability | Detail |
|------------|--------|
| Input | 128×128 `.npy` degraded images |
| Output | 256×256 `.npy` restored images |
| Scale | 2× super-resolution |
| Validation PSNR | 27.3819 dB |
| Validation SSIM | 0.7414 |
| Test coverage | 400/400 images, 0 failures |
| Inference | Standalone script, no dependencies on training env |
| Reproducibility | Seeds fixed, full code + checkpoint provided |

---

<div align="center">

Built with PyTorch · Trained on NVIDIA Tesla T4 · Validated on 400 test images

</div>
