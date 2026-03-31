"""
KTH-TIPS2 Dataset Module
v3: Data augmentation before FFT, precomputed DSP cache support.

Augmentations are applied to the raw grayscale image BEFORE computing the FFT.
This is important: a rotation in the spatial domain becomes a rotation in the
Cartesian spectrum (hard for CNN) vs a shift in the log-polar spectrum (easy).
This directly tests the theoretical motivation for log-polar.
"""

import json
import random
from pathlib import Path
from typing import List, Literal, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from extract_features import extract_all_features
from preprocess import cartesian_fft, logpolar_fft

SAMPLES = ["a", "b", "c", "d"]


def discover_dataset(root: str) -> Tuple[List[str], dict]:
    """Scan the KTH-TIPS2 directory and return material names + file paths."""
    root = Path(root)
    file_index = {}
    materials = sorted([d.name for d in root.iterdir() if d.is_dir()])

    for mat in materials:
        mat_dir = root / mat
        for sample_dir in sorted(mat_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            name = sample_dir.name.lower()
            sample_letter = name.split("_")[-1]
            if sample_letter not in SAMPLES:
                continue

            images = sorted(
                [
                    p
                    for p in sample_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                ]
            )
            if images:
                file_index[(mat, sample_letter)] = images

    return materials, file_index


def augment_image(img: np.ndarray) -> np.ndarray:
    """Apply random augmentations to grayscale image before FFT.

    Augmentations:
        - Random horizontal flip (50%)
        - Random vertical flip (50%)
        - Random rotation (0-360 degrees)
        - Random brightness/contrast jitter
    """
    h, w = img.shape

    # random flips
    if random.random() > 0.5:
        img = np.fliplr(img).copy()
    if random.random() > 0.5:
        img = np.flipud(img).copy()

    # random rotation (continuous, 0-360)
    angle = random.uniform(0, 360)
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # random brightness/contrast jitter
    alpha = random.uniform(0.8, 1.2)  # contrast
    beta = random.uniform(-15, 15)  # brightness
    img = np.clip(alpha * img + beta, 0, 255).astype(np.float32)

    return img


class KTHTIPS2Dataset(Dataset):
    """PyTorch Dataset for KTH-TIPS2 with FFT preprocessing.

    Args:
        root: Path to KTH-TIPS2 dataset root.
        samples: Which samples to include.
        fft_mode: "cartesian" or "logpolar".
        use_dsp: Whether to return the 80-dim DSP feature vector.
        dsp_cache_path: Path to precomputed dsp_features.json.
        img_size: Target image size before FFT.
        fft_size: Output size of the FFT spectrum for CNN input.
        augment: Whether to apply data augmentation (use True for train, False for test).
    """

    def __init__(
        self,
        root: str,
        samples: List[str],
        fft_mode: Literal["cartesian", "logpolar"] = "cartesian",
        use_dsp: bool = True,
        dsp_cache_path: str = None,
        img_size: int = 200,
        fft_size: int = 200,
        augment: bool = False,
    ):
        super().__init__()
        self.root = Path(root)
        self.fft_mode = fft_mode
        self.use_dsp = use_dsp
        self.img_size = img_size
        self.fft_size = fft_size
        self.augment = augment

        self.materials, file_index = discover_dataset(root)
        self.mat_to_idx = {m: i for i, m in enumerate(self.materials)}
        self.num_classes = len(self.materials)

        # load precomputed DSP features if available
        self.dsp_cache = None
        if use_dsp and dsp_cache_path and Path(dsp_cache_path).exists():
            with open(dsp_cache_path, "r") as f:
                self.dsp_cache = json.load(f)
            print(f"  Loaded precomputed DSP features ({len(self.dsp_cache)} images)")

        # collect all (path, label) pairs for the requested samples
        self.items = []
        for mat in self.materials:
            for s in samples:
                key = (mat, s)
                if key in file_index:
                    label = self.mat_to_idx[mat]
                    for p in file_index[key]:
                        self.items.append((p, label))

        aug_str = " +aug" if augment else ""
        cache_str = " (cached)" if self.dsp_cache else ""
        print(
            f"  Dataset: {len(self.items)} images, {self.num_classes} classes, "
            f"samples={samples}, mode={fft_mode}, dsp={use_dsp}{cache_str}{aug_str}"
        )

    def __len__(self):
        return len(self.items)

    def _load_gray(self, path: Path) -> np.ndarray:
        """Load image as grayscale numpy array, resized to self.img_size."""
        img = Image.open(path)
        img = ImageOps.grayscale(img)
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32)

    def __getitem__(self, idx) -> dict:
        path, label = self.items[idx]
        img = self._load_gray(path)

        # augment BEFORE FFT — this is what tests rotation/scale invariance
        if self.augment:
            img = augment_image(img)

        # compute FFT spectrum
        if self.fft_mode == "logpolar":
            spectrum = logpolar_fft(
                img, angular_bins=self.fft_size, radial_bins=self.fft_size
            )
        else:
            spectrum = cartesian_fft(img, output_size=self.fft_size)

        # (H, W) -> (1, H, W) for single-channel CNN input
        spectrum_tensor = torch.from_numpy(spectrum).unsqueeze(0)

        result = {
            "spectrum": spectrum_tensor,
            "label": torch.tensor(label, dtype=torch.long),
        }

        if self.use_dsp:
            # use precomputed cache (from un-augmented image)
            # augmented DSP would be different each time, but the cache gives
            # a stable baseline — the CNN branch handles the augmentation
            rel_path = str(path.relative_to(self.root))
            if self.dsp_cache and rel_path in self.dsp_cache:
                dsp_features = np.array(self.dsp_cache[rel_path], dtype=np.float32)
            else:
                dsp_features = extract_all_features(img)
            result["dsp"] = torch.from_numpy(dsp_features).float()

        return result


def get_fold_splits(test_sample: str) -> Tuple[List[str], List[str]]:
    """Return (train_samples, test_samples) for leave-one-sample-out CV."""
    train_samples = [s for s in SAMPLES if s != test_sample]
    return train_samples, [test_sample]
