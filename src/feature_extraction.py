from typing import Dict, Tuple

import numpy as np
from scipy.signal import welch


BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}


def compute_psd(signal: np.ndarray, fs: int) -> Tuple[np.ndarray, np.ndarray]:
    signal = np.asarray(signal, dtype=float)
    nperseg = min(256, len(signal))
    if nperseg < 8:
        nperseg = len(signal)
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    return freqs, psd


def bandpower(freqs: np.ndarray, psd: np.ndarray, band: Tuple[float, float]) -> float:
    low, high = band
    idx = np.logical_and(freqs >= low, freqs <= high)
    if not np.any(idx):
        return 0.0
    return float(np.trapz(psd[idx], freqs[idx]))


def extract_bandpowers(signal: np.ndarray, fs: int) -> Dict[str, float]:
    freqs, psd = compute_psd(signal, fs)
    features = {"total_power": float(np.trapz(psd, freqs))}
    for band_name, band_range in BANDS.items():
        features[band_name] = bandpower(freqs, psd, band_range)
    return features
