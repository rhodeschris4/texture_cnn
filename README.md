# Texture Classification with FFT + DSP Features

Texture classification on the [KTH-TIPS2-b](https://www.csc.kth.se/cvap/databases/kth-tips/) dataset using FFT magnitude spectra (Cartesian and Log-Polar) combined with handcrafted DSP features. Evaluation uses leave-one-sample-out 4-fold cross-validation across a 2×2 ablation (FFT mode × DSP features) plus a DSP-only baseline.

## Project Structure

```
├── train.py              # Training pipeline & ablation study
├── model.py              # CNN + MLP hybrid classifier
├── dataset.py            # KTH-TIPS2 dataset loader with FFT preprocessing
├── preprocess.py         # Cartesian & Log-Polar FFT computation
├── extract_features.py   # 46-dim (grayscale) / 144-dim (RGB) DSP feature extraction
├── precompute_dsp.py     # Precompute DSP features to JSON cache
├── main.py               # Visualization: FFT spectra, energy distributions
├── run.py                # Quick feature extraction demo
├── dsp_features.json     # Precomputed grayscale DSP features (46-dim)
└── dsp_features_rgb.json # Precomputed RGB DSP features (144-dim)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For PyTorch with CUDA, install the appropriate version for your system from [pytorch.org](https://pytorch.org/get-started/locally/) instead of the pip default.

### Dataset

Download KTH-TIPS2-b and place it in the project root so the structure looks like:
```
KTH-TIPS2-b/
├── aluminium_foil/
│   ├── sample_a/
│   ├── sample_b/
│   ├── sample_c/
│   └── sample_d/
├── brown_bread/
│   └── ...
└── ...
```

## Usage

### Full ablation study (Cartesian/Log-Polar × with/without DSP, plus DSP-only)

```bash
python train.py --data_root ./KTH-TIPS2-b --ablation --dsp_cache dsp_features.json
```

### Single configuration

```bash
# Log-polar FFT + DSP features
python train.py --data_root ./KTH-TIPS2-b --fft_mode logpolar --use_dsp --dsp_cache dsp_features.json

# DSP features only (no CNN)
python train.py --data_root ./KTH-TIPS2-b --dsp_only --dsp_cache dsp_features.json

# RGB mode
python train.py --data_root ./KTH-TIPS2-b --ablation --color_mode rgb --dsp_cache dsp_features_rgb.json
```

### Recompute DSP features (optional — precomputed caches are included)

```bash
# Grayscale (46-dim)
python precompute_dsp.py --data_root ./KTH-TIPS2-b

# RGB (144-dim)
python precompute_dsp.py --data_root ./KTH-TIPS2-b --color_mode rgb --output dsp_features_rgb.json
```

### Visualize FFT spectra

```bash
python main.py --mode compare
```

Plots are saved to `plots/` (auto-created).

## Model Architecture

The classifier has two branches fused before a final linear head:

- **CNN branch**: Processes FFT magnitude spectra (Cartesian or Log-Polar) through a ResNet-style network with residual blocks and adaptive pooling → 256-dim embedding.
- **MLP branch**: Processes the handcrafted DSP feature vector (radial energy profile, angular energy distribution, spectral centroid/spread/flatness, peak-to-average ratio, isotropy, dominant orientations) → 64-dim embedding.

Both branches can be used together or independently, controlled via CLI flags.

## DSP Features

Grayscale mode extracts 46 features per image from the FFT magnitude spectrum: 16-bin radial energy profile, top-3 peak frequencies, 18-bin angular energy distribution, and 9 scalar statistics (spectral centroid, spread, flatness, peak-to-average ratio, isotropy, 2 dominant orientations, angular std, angular skewness).

RGB mode extracts per-channel features (46 × 3 = 138) plus 6 cross-channel statistics (R/G/B magnitude correlations and energy ratios) for 144 total.
