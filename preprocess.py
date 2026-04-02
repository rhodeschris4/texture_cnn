"""
FFT Preprocessing Module
Computes Cartesian and Log-Polar FFT magnitude spectra for CNN input.
Supports both grayscale (1-channel) and RGB (3-channel) modes.
"""

import cv2
import numpy as np
from numpy.fft import fft2, fftshift


def compute_fft_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute centered FFT magnitude spectrum with log compression.

    Args:
        img: Single-channel image (H, W), uint8 or float.

    Returns:
        Log-compressed magnitude spectrum, same spatial size as input.
    """
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.max() > 1.0:
        img = img.astype(np.float32) / 255.0

    f = fft2(img)
    f_shifted = fftshift(f)
    mag = np.abs(f_shifted)
    mag = np.log1p(mag)
    return mag


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1]."""
    mn, mx = arr.min(), arr.max()
    if mx - mn > 1e-10:
        return ((arr - mn) / (mx - mn)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def cartesian_fft(img: np.ndarray, output_size: int = 200) -> np.ndarray:
    """Compute Cartesian FFT spectrum, resized and normalized for CNN input.

    Args:
        img: Grayscale (H, W) or RGB (H, W, 3) image.
        output_size: Resize spectrum to (output_size, output_size).

    Returns:
        Grayscale: (output_size, output_size)
        RGB: (3, output_size, output_size) — channels-first for PyTorch
    """
    if img.ndim == 3 and img.shape[2] == 3:
        channels = []
        for c in range(3):
            mag = compute_fft_magnitude(img[:, :, c])
            mag = cv2.resize(
                mag, (output_size, output_size), interpolation=cv2.INTER_LINEAR
            )
            channels.append(_normalize(mag))
        return np.stack(channels, axis=0)  # (3, H, W)
    else:
        mag = compute_fft_magnitude(img)
        mag = cv2.resize(
            mag, (output_size, output_size), interpolation=cv2.INTER_LINEAR
        )
        return _normalize(mag)


def logpolar_fft(
    img: np.ndarray, angular_bins: int = 200, radial_bins: int = 200
) -> np.ndarray:
    """Compute Log-Polar FFT spectrum for rotation/scale invariance.

    Args:
        img: Grayscale (H, W) or RGB (H, W, 3) image.
        angular_bins: Number of angular samples.
        radial_bins: Number of radial samples.

    Returns:
        Grayscale: (angular_bins, radial_bins)
        RGB: (3, angular_bins, radial_bins) — channels-first for PyTorch
    """

    def _single_channel_logpolar(single_ch):
        mag = compute_fft_magnitude(single_ch)
        H, W = mag.shape
        center = (W // 2, H // 2)
        max_radius = min(H, W) // 2
        mag_lp = cv2.warpPolar(
            mag,
            dsize=(radial_bins, angular_bins),
            center=center,
            maxRadius=max_radius,
            flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
        )
        return _normalize(mag_lp)

    if img.ndim == 3 and img.shape[2] == 3:
        channels = [_single_channel_logpolar(img[:, :, c]) for c in range(3)]
        return np.stack(channels, axis=0)  # (3, H, W)
    else:
        return _single_channel_logpolar(img)
