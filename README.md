# AI-Based Restoration of Degraded Images for Semiconductor Inspection

> A U-Net deep learning pipeline that reconstructs high-resolution semiconductor inspection images from degraded low-resolution inputs — achieving **27.38 dB PSNR** and **0.7414 SSIM** on a 400-image held-out test set.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Results](#results)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Training Configuration](#training-configuration)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Inference Interface](#inference-interface)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Reproducibility](#reproducibility)
- [Future Directions](#future-directions)

---

## Overview

Semiconductor inspection systems depend on pristine, high-resolution imagery to reliably detect defects, measure critical dimensions, and flag manufacturing anomalies at nanometer scales. In practice, real imaging pipelines introduce a combination of spatial resolution loss, shot noise, and sensor artifacts — degradation that can obscure exactly the fine features inspection is designed to catch.

This project trains a **U-Net image restoration network** to recover those features. Given a 128×128 degraded sensor output, the model produces a clean 256×256 reconstruction that preserves structural detail critical for downstream defect analysis.

**What the model does:**
- Removes noise and sensor artifacts from degraded inputs
- Performs 2× super-resolution reconstruction (128×128 → 256×256)
- Preserves fine structural textures and edges needed for defect detection

---

## Problem Statement

Real-world semiconductor imaging introduces three primary degradation modes:

| Degradation | Effect on Inspection |
|---|---|
| Spatial resolution loss | Fine defects and pattern edges become unresolvable |
| Shot noise | Random pixel variance obscures low-contrast features |
| Sensor artifacts | Systematic distortions corrupt structural measurements |

The pipeline addresses all three in a single learned pass:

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

## Results

Evaluated on a held-out **320-image validation split** (10% of training data):

| Metric | Score |
|---|---|
| **PSNR** | 27.3819 dB |
| **SSIM** | 0.7414 |
| **L1 Validation Loss** | 0.034590 |
| **Best Checkpoint Epoch** | 28 / 30 |
| **Test Set Coverage** | 400 / 400 images |

### Test Set Verification

The full evaluation pipeline was validated on all 400 test images with zero failures:

```
Input files  : 400
Output files : 400
Bad shape    : 0
Bad dtype    : 0
Bad range    : 0

✅ ALL OUTPUTS ARE VALID.
```

---

## Architecture

The model is a **U-Net encoder–decoder** with symmetric skip connections. Skip connections allow low-level features (edges, textures, fine structure) to bypass the bottleneck and directly inform high-resolution reconstruction — preventing the information compression that a pure encoder-decoder would impose.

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

### DoubleConv Block

Used at every encoder and decoder stage:

```
3×3 Conv → BatchNorm → ReLU → 3×3 Conv → BatchNorm → ReLU
```

**Why DoubleConv?** Two convolutions per stage increase the effective receptive field without additional pooling. BatchNorm stabilizes activations across depth; ReLU introduces nonlinearity; the paired structure improves gradient flow during training.

---

## Dataset

The dataset consists of paired `.npy` image arrays: a degraded 128×128 input for every clean 256×256 ground truth.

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
|---|---|
| Training | 2,880 |
| Validation | 320 |
| **Total (train + val)** | **3,200** |
| Test | 400 |

**Preprocessing notes:**
- Ground-truth images are pre-normalized to `[0, 1]`
- NoisyLR inputs may contain values slightly outside `[0, 1]` — these are clipped at the start of the inference pipeline

> Raw training datasets are not included in this repository.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Architecture | U-Net (custom) |
| Input → Output resolution | 128×128 → 256×256 |
| Scale factor | 2× |
| Batch size | 8 |
| Epochs | 30 |
| Loss function | L1 Loss |
| Optimizer | Adam |
| Initial learning rate | 1×10⁻⁴ |
| LR scheduler | ReduceLROnPlateau |
| LR reduction factor | 0.5 |
| Scheduler patience | 3 epochs |
| Output activation | Sigmoid |
| Training hardware | NVIDIA Tesla T4 |

### Why L1 Loss?

L1 (Mean Absolute Error) was chosen over MSE for two reasons specific to this domain:

1. **Robustness to outliers.** Semiconductor images after noise corruption often contain extreme pixel values. L1 penalizes these proportionally rather than quadratically, preventing the loss from being dominated by a small number of corrupted pixels.
2. **Sharpness.** L1 encourages sharp reconstruction without over-penalizing moderate pixel deviations — MSE's quadratic penalty tends to produce blurry outputs as the model hedges toward the mean.

### Learning Rate Schedule

Adam starts at `1×10⁻⁴`. `ReduceLROnPlateau` halves the learning rate whenever validation loss fails to improve for 3 consecutive epochs. This lets the optimizer make large adjustments early and refine fine reconstruction details in later stages without manual intervention.

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/amey-thakare/AI-Image-Restoration.git
cd AI-Image-Restoration
pip install -r requirements.txt
```

**Tested dependencies:**
```
numpy==2.4.6
torch==2.13.0
tqdm==4.68.3
scikit-image==0.26.0
```

### 2. Run Inference

The official hackathon entry point is `run.py`, which follows the required KLA submission interface:

```bash
python run.py <input-dir> <output-dir>
```

**Example:**
```bash
python run.py ./NoisyLR ./restored_outputs
```

### 3. Train From Scratch

```bash
python train.py
```

Hardware is auto-detected in order: **CUDA → MPS → CPU**. The best checkpoint is automatically saved to `models/U_Net_Image_Restoration_Best.pth`.

---

## Inference Interface

`run.py` is the complete, self-contained inference pipeline. It requires no internet access, API keys, external downloads, or manual configuration.

**Input requirements:**
- Directory of `.npy` grayscale arrays
- Expected input shape: `(128, 128)`
- dtype: `float32`

**Output guarantees:**
- One output file per input, with the **exact same filename**
- Output shape: `(256, 256)`
- dtype: `float32`
- Values clipped to `[0, 1]`
- No `NaN` or `Inf` values

**Device selection:** CUDA → MPS → CPU (automatic, no code changes needed)

**Model weights** are bundled at `models/U_Net_Image_Restoration_Best.pth`. Nothing is fetched at runtime.

---

## Evaluation Pipeline

`evaluate.py` is an auxiliary script that runs full inference and output validation in a single pass. The official hackathon entry point remains `run.py`.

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

---

## Repository Structure

```
AI-Image-Restoration/
│
├── README.md                              ← This file
├── requirements.txt                       ← Python dependencies
├── run.py                                 ← Official hackathon entry point
├── train.py                               ← Full training pipeline
├── evaluate.py                            ← Standalone inference + validation
│
├── models/
│   └── U_Net_Image_Restoration_Best.pth  ← Best checkpoint (Epoch 28)
│
├── notebooks/
│   └── AI_Image_Restoration.ipynb        ← Experimental training notebook
│
└── outputs/
    └── restored_test_outputs/             ← 400 restored test images
        ├── 000000.npy
        ├── 000001.npy
        └── ...
```

---

## Reproducibility

The training script seeds all random state before any data loading or model initialization:

```python
random.seed(42)
numpy.random.seed(42)
torch.manual_seed(42)
```

Everything needed to reproduce the submission is in this repository:

| Artifact | Location |
|---|---|
| Training code | `train.py` |
| Experimental notebook | `notebooks/AI_Image_Restoration.ipynb` |
| Trained model weights | `models/U_Net_Image_Restoration_Best.pth` |
| Official inference entry point | `run.py` |
| Auxiliary evaluation script | `evaluate.py` |
| Dependencies | `requirements.txt` |
| Restored test outputs | `outputs/restored_test_outputs/` |

---

## Hardware

| Stage | Hardware |
|---|---|
| Training | NVIDIA Tesla T4 (Google Colab) |
| Inference | Auto-detected: CUDA GPU → MPS → CPU fallback |

---

## Future Directions

The U-Net baseline establishes strong foundations. Several directions could meaningfully improve performance:

- **Residual / Dense connections** — reduce vanishing gradient effects in deeper variants of the architecture
- **Attention gates** — focus decoder reconstruction on semantically important regions, suppressing irrelevant background features
- **Perceptual / SSIM loss** — train directly toward structural quality metrics rather than pixel-level MAE
- **Noise-aware conditioning** — pass an estimated noise map as auxiliary input to give the model explicit signal about degradation severity
- **Test-time augmentation** — average predictions over flipped and rotated inputs to reduce spatial bias
- **Modern SR architectures** — EDSR, RRDB, or SwinIR for state-of-the-art super-resolution at this scale factor

---

## Summary

| Capability | Detail |
|---|---|
| Input | 128×128 `.npy` degraded grayscale images |
| Output | 256×256 `.npy` restored grayscale images |
| Scale | 2× super-resolution |
| Validation PSNR | 27.3819 dB |
| Validation SSIM | 0.7414 |
| Test coverage | 400/400 images, 0 failures |
| Inference | `python run.py <input-dir> <output-dir>` — fully offline |
| Reproducibility | Fixed seeds, full code + checkpoint included |

---

*Built with PyTorch · Trained on NVIDIA Tesla T4 · Validated on 400 test images*
