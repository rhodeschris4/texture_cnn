import numpy as np
from numpy.fft import fft2, fftshift
from numpy.matlib import meshgrid


# FFT preprocessing functions
def compute_magnitude(img: np.ndarray) -> np.ndarray:
    # normalize img to [0.0, 1.0] if needed
    if img.dtype == np.uint8:
        img = img.astype(np.float32)

    # perform fft, shift and get magnitude
    f = fft2(img)
    f_shifted = fftshift(f)
    mag = np.abs(f_shifted)

    return mag


def get_grid(mag: np.ndarray):
    # returns radius and angle arrays for magnitude spectrum

    H, W = mag.shape
    cy, cx = H // 2, W // 2
    y = np.arange(H) - cy
    x = np.arange(W) - cx
    xx, yy = meshgrid(x, y)
    radius = np.sqrt(xx**2 + yy**2)
    angles = np.arctan2(yy, xx)
    return radius, angles


def radial_energy_profile(mag: np.ndarray, n_bins: int = 32) -> np.ndarray:
    # calculating amount of energy at each frequency distance from the center,
    # frequency distance being the linspace of the amount of bins

    radius, _ = get_grid(mag)
    max_r = np.sqrt((mag.shape[0] // 2) ** 2 + (mag.shape[1] // 2) ** 2)
    bins = np.linspace(0, max_r, n_bins + 1)
    profile = np.zeros(n_bins)

    for i in range(n_bins):
        # which pixels are in ring i
        mask = (radius >= bins[i]) & (radius < bins[i + 1])
        if mask.sum() > 0:
            profile[i] = mag[mask].mean()  # avg magnitude in specific ring

    return profile


def band_energy_ratio(mag: np.ndarray, n_bands: int = 3) -> np.ndarray:
    # this function splits the specturm into n amount of bands
    # and retusn the fraction of the total energy in each band

    radius, _ = get_grid(mag)
    max_r = np.sqrt((mag.shape[0] // 2) ** 2 + (mag.shape[1] // 2) ** 2)
    band_edges = np.linspace(0, max_r, n_bands + 1)
    energy = mag**2
    total = energy.sum()
    ratios = np.zeros(n_bands)

    # similar logic as func above, but we use energy istead of frequency
    for i in range(n_bands):
        mask = (radius >= band_edges[i]) & (radius < band_edges[i + 1])
        ratios[i] = energy[mask].sum() / (total + 1e-10)  # 1e-10 so we dont divide by 0

    return ratios


def dominant_peak_freq(mag: np.ndarray, n_peaks: int = 3) -> np.ndarray:
    # finds the radial frequencies of the top N magnitude peaks, excluding DC

    radius, _ = get_grid(mag)

    # mask out DC
    dc_mask = radius < 5
    mag_no_dc = mag.copy()
    mag_no_dc[dc_mask] = 0

    # list of 3 indices pointing to the n_peaks biggest values
    flat_idx = np.argsort(mag_no_dc.ravel())[::-1][:n_peaks]

    # radial freq of the n_peaks dominant peaks in spectrum
    peak_freqs = radius.ravel()[flat_idx]

    return peak_freqs


def spectral_centroid(mag: np.ndarray) -> float:
    # compute mean radial frequency weighted by mag
    # high = concentration at high freqs
    # low = concentration at low freqs

    radius, _ = get_grid(mag)
    centroid = (mag * radius).sum() / (mag.sum() + 1e-10)
    return float(centroid)


def spectral_spread(mag: np.ndarray) -> float:
    # finds variance of radial freq weighted by magnitude
    # measures how spread out energy is across freqs

    radius, _ = get_grid(mag)
    centroid = spectral_centroid(mag)
    spread = (mag * (radius - centroid) ** 2).sum() / (mag.sum() + 1e-10)
    return float(spread)


def spectral_flatness(mag: np.ndarray) -> float:
    # computes the spectral flatness: geometric mean / arithetic mean of mag
    # value close to 1 = noise like (flat spectrum)
    # value close to 0 = periodic (energy concentrated at specific freqs)

    flat_mag = mag.ravel()
    flat_mag = flat_mag[flat_mag > 0]
    geo_mean = np.exp(np.mean(np.log(flat_mag)))
    arith_mean = flat_mag.mean()
    return float(geo_mean / (arith_mean + 1e-10))


def peak_to_avg_ratio(mag: np.ndarray) -> float:
    # computes max mag / mean mag
    # high val = strong periodicity
    # low val = stochastic texture

    radius, _ = get_grid(mag)
    dc_mask = radius < 5
    mag_no_dc = mag.copy()
    mag_no_dc[dc_mask] = 0
    return float(mag_no_dc.max() / (mag_no_dc.mean() + 1e-10))


def angular_energy_distribution(mag: np.ndarray, n_bins: int = 36) -> np.ndarray:
    # split spectrum into n_bins and computes total energy per angular bin
    # returns total energy in each angular bin
    # splits it into pizza slices
    # FFT spectrum is symmetric so we use angles [0, pi) and fold other half in

    radius, angles = get_grid(mag)

    dc_mask = radius < 5
    mag_no_dc = mag.copy()
    mag_no_dc[dc_mask] = 0

    # fold angles into [0, pi)
    angles_folded = angles % np.pi
    bins = np.linspace(0, np.pi, n_bins + 1)
    ang_energy = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (angles_folded >= bins[i]) & (angles_folded < bins[i + 1])
        ang_energy[i] = (mag_no_dc[mask] ** 2).sum()

    return ang_energy


def isotropy_ratio(mag: np.ndarray) -> float:
    # measures how isotropically energy is distributed across angles
    # val near 1 = isotropic (no dominant direstion)
    # vale near 0 = strongly directional

    ang_energy = angular_energy_distribution(mag)
    return float(ang_energy.min() / (ang_energy.max() + 1e-10))


def dominant_orientation(mag: np.ndarray) -> float:
    # returns angle in degrees of dominant energy direction
    # angle of angular bin with highest energy

    n_bins = 36
    ang_energy = angular_energy_distribution(mag, n_bins=n_bins)
    dominant_bin = np.argmax(ang_energy)
    bin_width = 180.0 / n_bins

    # bin_width / 2 to get middle of bin
    angle_deg = dominant_bin * bin_width + bin_width / 2

    return float(angle_deg)


def extract_all_features(img: np.ndarray) -> np.ndarray:
    mag = compute_magnitude(img)

    # vector features
    radial = radial_energy_profile(mag, n_bins=32)
    bands = band_energy_ratio(mag, n_bands=3)
    peaks = dominant_peak_freq(mag, n_peaks=3)
    ang_dist = angular_energy_distribution(mag, n_bins=36)

    # scalar features
    scalars = np.array(
        [
            spectral_centroid(mag),
            spectral_spread(mag),
            spectral_flatness(mag),
            peak_to_avg_ratio(mag),
            isotropy_ratio(mag),
            dominant_orientation(mag),
        ]
    )

    features = np.concatenate([radial, bands, peaks, ang_dist, scalars])
    return features  # shape: (80,)
