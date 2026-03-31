# Log-Polar Fourier Texture Classification
### DSP Class Project Outline

---

## Project Statement
Investigate whether representing the 2D FFT magnitude spectrum in log-polar coordinates improves texture classification compared to the standard Cartesian representation, grounded in the theory of the Fourier-Mellin transform and its invariance properties.

---

## 1. Theoretical Background

- 2D Fourier transform and the magnitude spectrum for texture representation
- The Fourier shift theorem — why rotation/scaling in spatial domain maps to rotation/shift in frequency domain
- Log-polar coordinate transform of the spectrum
- Connection to the Fourier-Mellin transform and its classical rotation + scale invariance properties
- Motivation for why this representation should help a CNN learn invariant features more easily

---

## 2. Dataset

**Primary: KTH-TIPS2**
- ~4700 images across 11 material categories (wood, paper, fabric, stone, etc.)
- Controlled variation in scale, illumination, and pose — directly tests your invariance claims
- Publicly available, well-documented splits

**Why this dataset:**
The controlled scale and rotation variations allow you to directly validate whether log-polar helps under the exact conditions your theory predicts, rather than just measuring aggregate accuracy.

---

## 3. Implementation Plan

### 3a. Preprocessing Pipeline
- Load grayscale textures
- Compute 2D FFT → apply `fftshift` to center DC component
- Compute log-magnitude spectrum: `log(1 + |F|)`
- **Cartesian path:** resize and normalize → CNN input
- **Log-polar path:** resample spectrum onto log-polar grid (implement manually or via `cv2.warpPolar` with log flag) → normalize → CNN input

### 3b. Hand-Crafted DSP Features (appended to both paths)
- Radial energy profile (energy as a function of frequency magnitude)
- Angular energy distribution (energy binned by orientation angle)
- Spectral centroid and spread
- Spectral flatness
- Dominant peak frequency and peak-to-average ratio
- Isotropy ratio

### 3c. Model Architecture
```
Input (FFT image)
      ↓
   CNN Branch
(simple: 3-4 conv layers)
      ↓
  Feature Vector
      
DSP Features Vector
      ↓
   MLP Branch
(2 dense layers)

Both → Concatenate → Dense layers → Softmax classifier
```
Keep the CNN small and simple — the contribution is the representation, not the architecture.

### 3d. Training Details
- Train/val/test split following standard KTH-TIPS2 protocol
- Cross-entropy loss, Adam optimizer
- Data augmentation in spatial domain only (not frequency, to keep things clean)
- Early stopping on validation loss

---

## 4. Experiments & Ablations

The core comparison is a 2x2 ablation table:

|  | Without DSP Features | With DSP Features |
|---|---|---|
| **Cartesian FFT** | Baseline | + DSP |
| **Log-Polar FFT** | + Log-Polar | Full Model |

**Additional experiments if time allows:**
- Per-variation analysis: does log-polar help more under scale variation vs. rotation variation specifically?
- Visualization: plot what the CNN attends to in Cartesian vs. log-polar spectrum (Grad-CAM)
- Effect of log-polar resampling resolution

---

## 5. Evaluation Metrics
- Top-1 classification accuracy (primary)
- Per-class accuracy to spot where the representation helps/hurts
- Confusion matrix

---

## 6. Written Report Structure

1. **Introduction** — texture classification problem, motivation for frequency domain approaches
2. **Related Work** — FFT-based texture methods, CNN texture classifiers, Fourier-Mellin in classical vision
3. **Theory** — derive the invariance properties, connect to Mellin transform
4. **Method** — pipeline, architecture, DSP features
5. **Experiments** — dataset, setup, ablation table, analysis
6. **Conclusion** — what worked, limitations, future directions (bispectrum, phase-aware, domain-specific datasets)

---

## 7. Timeline (approximate 8-week project)

| Week | Task |
|---|---|
| 1 | Literature review, DSP theory section |
| 2 | Dataset setup, preprocessing pipeline, FFT visualization |
| 3 | Implement Cartesian baseline + CNN |
| 4 | Implement log-polar resampling + DSP feature extraction |
| 5 | Run experiments, generate ablation table |
| 6 | Analysis, visualizations, Grad-CAM |
| 7 | Write report |
| 8 | Buffer / polish / paper extension planning |

---

## 8. Path to a Paper

If results are promising, the natural extension is:
- Test on a second dataset (DTD or a domain-specific one) to show generalization
- Add a more rigorous analysis of the invariance gains under controlled transformations
- Target a workshop at CVPR, ICCV, or a signal processing venue like ICASSP or EUSIPCO — the DSP theory angle fits well at signal processing venues where ML-heavy texture papers are less common
