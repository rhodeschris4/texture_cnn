"""
FFT Preprocessing Module
Computes Cartesian and Log-Polar FFT magnitude spectra for CNN input.
"""

import cv2
import numpy as np
from numpy.fft import fft2, fftshift


def compute_fft_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute centered FFT magnitude spectrum with log compression.
    
    Args:
        img: Grayscale image (H, W), uint8 or float.
    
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
    mag = np.log1p(mag)  # log(1 + mag) for dynamic range compression
    return mag


def cartesian_fft(img: np.ndarray, output_size: int = 128) -> np.ndarray:
    """Compute Cartesian FFT spectrum, resized and normalized for CNN input.
    
    Args:
        img: Grayscale image (H, W).
        output_size: Resize spectrum to (output_size, output_size).
    
    Returns:
        Normalized spectrum in [0, 1], shape (output_size, output_size).
    """
    mag = compute_fft_magnitude(img)
    mag_resized = cv2.resize(mag, (output_size, output_size), interpolation=cv2.INTER_LINEAR)

    # normalize to [0, 1]
    mn, mx = mag_resized.min(), mag_resized.max()
    if mx - mn > 1e-10:
        mag_resized = (mag_resized - mn) / (mx - mn)
    else:
        mag_resized = np.zeros_like(mag_resized)

    return mag_resized.astype(np.float32)


def logpolar_fft(img: np.ndarray, angular_bins: int = 128, radial_bins: int = 128) -> np.ndarray:
    """Compute Log-Polar FFT spectrum for rotation/scale invariance.
    
    The log-polar transform converts:
        - Rotation in spatial domain → Translation along angular axis
        - Scaling in spatial domain → Translation along radial axis
    
    This makes the CNN's translation-equivariant convolutions naturally
    handle rotation and scale variations.
    
    Args:
        img: Grayscale image (H, W).
        angular_bins: Number of angular samples (height of output).
        radial_bins: Number of radial samples (width of output).
    
    Returns:
        Normalized log-polar spectrum in [0, 1], shape (angular_bins, radial_bins).
    """
    mag = compute_fft_magnitude(img)

    H, W = mag.shape
    center = (W // 2, H // 2)  # cv2 uses (x, y) convention
    max_radius = min(H, W) // 2

    # warpPolar with WARP_POLAR_LOG gives log-polar mapping
    mag_logpolar = cv2.warpPolar(
        mag,
        dsize=(radial_bins, angular_bins),
        center=center,
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
    )

    # normalize to [0, 1]
    mn, mx = mag_logpolar.min(), mag_logpolar.max()
    if mx - mn > 1e-10:
        mag_logpolar = (mag_logpolar - mn) / (mx - mn)
    else:
        mag_logpolar = np.zeros_like(mag_logpolar)

    return mag_logpolar.astype(np.float32)
