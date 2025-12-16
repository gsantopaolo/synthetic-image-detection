# AI Image Detection

Detect AI-generated images using gradient features, frequency analysis, and deep learning.

> **📖 Companion code for:** [AI Image Detection: More Robust Than You Think](https://genmind.ch/posts/AI-Image-Detection-More-Robust-Than-You-Think/)  
> Read the full article to understand the methodology, results, and why detection is more robust than skeptics claim.

---

## Overview

This project implements three detection methods:
- **Gradient Features**: Sobel gradient statistics (14 features)
- **FFT Features**: Radial frequency profiles (9 features)
- **Simple CNN**: 3-layer convolutional neural network

Performance under real-world conditions (JPEG compression, resizing):
- **Raw images**: 72-94% AUC
- **JPEG Q=75**: 72-95% AUC (minimal degradation!)
- **Resized 0.5x**: 71-92% AUC

## Quick Start

### 1. Installation

```bash
git clone https://github.com/gsantopaolo/synthetic-image-detection
cd synthetic-image-detection
conda create -n "syntetic-image" python=3.11.7  
conda activate syntetic-image  
pip install -r requirements.txt
```

### 2. Train Models (First Time Only)

```bash
python train.py
```

This will:
- Download CIFAKE dataset (~200 MB)
- Train three detectors on 5,000 images
- Test under 3 scenarios (raw, JPEG, resize)
- Generate 5 visualization plots
- **Save trained models to `models/` directory**

Training takes ~15-30 minutes on CPU, ~5 minutes on GPU.

### 3. Detect AI Images

Once models are trained, use the inference script:

```bash
# Single image
python detector.py photo.jpg

# Folder of images
python detector.py images_folder/

# JSON output
python detector.py photo.jpg --format json

# Use specific detector
python detector.py photo.jpg --model cnn

# Custom threshold
python detector.py photo.jpg --threshold 0.7
```

## Usage Examples

### Simple Detection (Default - Ensemble)

By default, `detector.py` uses **ensemble mode** which combines all three methods:
- **Gradient features**: 20% weight (Sobel edge statistics)
- **FFT features**: 30% weight (frequency analysis)  
- **CNN**: 50% weight (deep learning)

```bash
$ python detector.py example.jpg
📂 Loading models from models/...
✅ Models loaded successfully
   Trained on: 2025-12-16
   Dataset: CIFAKE

======================================================================
📄 File: photo.jpg
🎯 Verdict: 🤖 AI (Real: 23.0% | AI: 77.0%)

Method                          Real    AI     Prediction
------------------------------  ------  -----  ------------
Gradient Features (20% weight)  35.0%   65.0%  🤖 AI
FFT Features (30% weight)       18.0%   82.0%  🤖 AI
CNN (50% weight)                12.0%   88.0%  🤖 AI
Ensemble (Final)                23.0%   77.0%  🤖 AI
======================================================================
```

**Ensemble formula**: `0.2 × 65% + 0.3 × 82% + 0.5 × 88% = 77% AI`

**Table shows:**
- Each method's confidence (Real vs AI percentages)
- Ensemble weights (20%, 30%, 50%)
- Individual predictions (all three agree: AI)
- Final ensemble verdict

---

### Batch Processing

Process entire folders:

```bash
$ python detector.py images/

======================================================================
🔍 Processing 3 images...
======================================================================

======================================================================
📄 File: image1.jpg
🎯 Verdict: 📷 Real (Real: 89.0% | AI: 11.0%)

Method                          Real    AI     Prediction
------------------------------  ------  -----  ------------
Gradient Features (20% weight)  93.0%   7.0%   📷 Real
FFT Features (30% weight)       88.0%   12.0%  📷 Real
CNN (50% weight)                87.0%   13.0%  📷 Real
Ensemble (Final)                89.0%   11.0%  📷 Real
======================================================================

======================================================================
📄 File: image2.jpg
🎯 Verdict: 🤖 AI (Real: 34.0% | AI: 66.0%)

Method                          Real    AI     Prediction
------------------------------  ------  -----  ------------
Gradient Features (20% weight)  45.0%   55.0%  🤖 AI
FFT Features (30% weight)       38.0%   62.0%  🤖 AI
CNN (50% weight)                26.0%   74.0%  🤖 AI
Ensemble (Final)                34.0%   66.0%  🤖 AI
======================================================================

... (output for image3.jpg)

======================================================================
✅ Processed 3 images
======================================================================
```

---

### JSON Output (for automation)

Use `--format json` for machine-readable output, perfect for:
- API integrations
- Automated pipelines
- Logging to databases
- Batch analysis scripts

```bash
$ python detector.py photo.jpg --format json
{
  "file": "photo.jpg",
  "predictions": {
    "gradient": 0.65,
    "fft": 0.82,
    "cnn": 0.88,
    "ensemble": 0.77
  },
  "verdict": "AI",
  "confidence": "high"
}
```

---

### Using Specific Detectors

Choose individual methods with `--model`:

```bash
# CNN only (fastest, highest accuracy: 85-97% AUC)
python detector.py photo.jpg --model cnn

# Gradient features only (70-75% AUC, most robust to resize)
python detector.py photo.jpg --model gradient

# FFT features only (71-83% AUC, frequency analysis)
python detector.py photo.jpg --model fft
```

---

### Custom Threshold

Adjust sensitivity with `--threshold` (default: 0.5):

```bash
# Stricter detection (fewer false positives)
python detector.py photo.jpg --threshold 0.7

# More sensitive detection (fewer false negatives)
python detector.py photo.jpg --threshold 0.3
```

## Detector Options

| Flag | Options | Description |
|------|---------|-------------|
| `--model` | `gradient`, `fft`, `cnn`, `ensemble` | Which detector to use (default: ensemble) |
| `--threshold` | `0.0` to `1.0` | Classification threshold (default: 0.5) |
| `--format` | `simple`, `json` | Output format (default: simple) |
| `--models-dir` | path | Models directory (default: `models/`) |

## Project Structure

```
synthetic-image-detection/
├── train.py                 # Training script
├── detector.py              # Inference CLI tool
├── utils.py                 # Shared feature extraction
├── models/                  # Saved models (after training)
│   ├── cnn_model.pt                  # PyTorch CNN weights
│   ├── gradient_classifier.joblib    # Gradient detector
│   ├── gradient_scaler.joblib        # Gradient preprocessor
│   ├── fft_classifier.joblib         # FFT detector
│   ├── fft_scaler.joblib             # FFT preprocessor
│   └── metadata.json                 # Training info
├── detection_results/       # Visualization plots
│   ├── performance_degradation.png
│   ├── pca_comparison.png
│   ├── sample_images_gradients.png
│   ├── fft_spectra_comparison.png
│   └── radial_frequency_profile.png
├── dataset/                 # Downloaded CIFAKE data
├── requirements.txt
└── README.md
```

## How It Works

### Training (`train.py`)

1. **Downloads** CIFAKE dataset (CIFAR-10 vs Stable Diffusion)
2. **Trains** three detectors on 5,000 training images
3. **Tests** on 2,000 validation images under 3 scenarios:
   - Raw images (baseline)
   - JPEG Q=75 compression
   - Resize 0.5x then back
4. **Saves** trained models to `models/` directory
5. **Generates** 5 visualization plots

### Inference (`detector.py`)

1. **Loads** saved models from `models/` directory
2. **Preprocesses** input image (resize to 32x32)
3. **Extracts** features (gradients, FFT)
4. **Predicts** with all three detectors
5. **Ensembles** predictions (weighted average)
6. **Outputs** probability and verdict

## Model Files

| File | Format | Size | Purpose |
|------|--------|------|---------|
| `cnn_model.pt` | PyTorch | ~50 KB | CNN weights |
| `gradient_classifier.joblib` | scikit-learn | ~5 KB | Gradient LogisticRegression |
| `gradient_scaler.joblib` | scikit-learn | ~2 KB | Gradient StandardScaler |
| `fft_classifier.joblib` | scikit-learn | ~4 KB | FFT LogisticRegression |
| `fft_scaler.joblib` | scikit-learn | ~2 KB | FFT StandardScaler |
| `metadata.json` | JSON | ~1 KB | Training metadata |

**Total**: ~64 KB (very lightweight!)

## Limitations

- Trained on CIFAR-10 (32x32 images) vs Stable Diffusion v1.4
- May not generalize to newer generators (DALL-E 3, Midjourney v6)
- Performance degrades under extreme conditions (JPEG Q<30, multiple re-compressions)
- Cross-generator generalization not tested

## Citation

If you use this code, please cite:

```bibtex
@misc{ai-image-detection-2025,
  author = {Gian Paolo Santopaolo},
  title = {AI Image Detection: Gradient, FFT, and CNN Approaches},
  year = {2025},
  url = {https://github.com/gsantopaolo/synthetic-image-detection}
}
```

## License

MIT License - see LICENSE file for details.

## References

- CIFAKE Dataset: [HuggingFace](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset)
- GenImage Benchmark: [arXiv:2306.08571](https://arxiv.org/abs/2306.08571)
- Blog post: [genmind.ch](https://genmind.ch)
