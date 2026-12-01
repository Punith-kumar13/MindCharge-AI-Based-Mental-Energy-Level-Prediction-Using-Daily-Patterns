from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch

from src.feature_extraction import extract_bandpowers
from src.utils import derive_energy_labels, ensure_dirs, min_max_scale, robust_zscore, save_json


DEFAULT_SAMPLE_RATE = 512  # MindSet/NeuroSky devices often report 512Hz raw signal


def bandpass_filter(signal: np.ndarray, fs: int, low: float = 0.5, high: float = 45.0) -> np.ndarray:
    nyq = 0.5 * fs
    low_norm = low / nyq
    high_norm = high / nyq
    b, a = butter(4, [low_norm, high_norm], btype="band")
    return filtfilt(b, a, signal)


def notch_filter(signal: np.ndarray, fs: int, freq: float = 60.0, quality: float = 30.0) -> np.ndarray:
    nyq = 0.5 * fs
    freq_norm = freq / nyq
    if freq_norm >= 1:
        return signal
    b, a = iirnotch(freq_norm, quality)
    return filtfilt(b, a, signal)


def remove_artifacts(signal: np.ndarray, z_thresh: float = 5.0) -> np.ndarray:
    zscores = robust_zscore(signal)
    cleaned = signal.copy()
    median = float(np.median(signal))
    cleaned[np.abs(zscores) > z_thresh] = median
    return cleaned


def preprocess_signal(signal: np.ndarray, fs: int) -> np.ndarray:
    if len(signal) < 8:
        return signal
    filtered = notch_filter(signal, fs=fs, freq=60.0)
    filtered = bandpass_filter(filtered, fs=fs, low=0.5, high=45.0)
    filtered = remove_artifacts(filtered)
    return filtered


def window_signal(signal: np.ndarray, window_size: int, step_size: int) -> List[np.ndarray]:
    windows = []
    for start in range(0, len(signal) - window_size + 1, step_size):
        windows.append(signal[start : start + window_size])
    return windows


def build_feature_set(
    eeg_csv: Path,
    processed_dir: Path,
    features_dir: Path,
    fs: int = DEFAULT_SAMPLE_RATE,
    window_sec: float = 1.0,
    overlap: float = 0.5,
) -> Tuple[Path, Dict[str, float]]:
    ensure_dirs(processed_dir, features_dir)

    df = pd.read_csv(eeg_csv)
    df = df.dropna(subset=["Raw"]).copy()
    meditation_col = "Mediation" if "Mediation" in df.columns else "Meditation"
    required_cols = [
        "SubjectID",
        "VideoID",
        "Attention",
        meditation_col,
        "Raw",
        "Delta",
        "Theta",
        "Alpha1",
        "Alpha2",
        "Beta1",
        "Beta2",
        "Gamma1",
        "Gamma2",
    ]
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["SubjectID", "VideoID", "Raw"])

    min_group_len = df.groupby(["SubjectID", "VideoID"]).size().min()
    window_size = min(int(fs * window_sec), int(min_group_len))
    step_size = max(1, int(window_size * (1 - overlap)))

    all_features = []
    window_meta = []
    all_windows = []

    for (subject_id, video_id), group in df.groupby(["SubjectID", "VideoID"], sort=False):
        raw = group["Raw"].values.astype(float)
        if len(raw) < window_size:
            continue
        filtered = preprocess_signal(raw, fs=fs)
        windows = window_signal(filtered, window_size, step_size)
        attention = group["Attention"].values.astype(float)
        meditation = group[meditation_col].values.astype(float)
        delta_band = group["Delta"].values.astype(float)
        theta_band = group["Theta"].values.astype(float)
        alpha_band = (group["Alpha1"].values.astype(float) + group["Alpha2"].values.astype(float))
        beta_band = (group["Beta1"].values.astype(float) + group["Beta2"].values.astype(float))
        gamma_band = (group["Gamma1"].values.astype(float) + group["Gamma2"].values.astype(float))

        for w_idx, window in enumerate(windows):
            start = w_idx * step_size
            end = start + window_size
            att_mean = float(np.mean(attention[start:end])) if end <= len(attention) else float(np.mean(attention))
            med_mean = float(np.mean(meditation[start:end])) if end <= len(meditation) else float(np.mean(meditation))

            psd_feats = extract_bandpowers(window, fs=fs)
            feats = {
                "delta": float(np.mean(delta_band[start:end])) if end <= len(delta_band) else float(np.mean(delta_band)),
                "theta": float(np.mean(theta_band[start:end])) if end <= len(theta_band) else float(np.mean(theta_band)),
                "alpha": float(np.mean(alpha_band[start:end])) if end <= len(alpha_band) else float(np.mean(alpha_band)),
                "beta": float(np.mean(beta_band[start:end])) if end <= len(beta_band) else float(np.mean(beta_band)),
                "gamma": float(np.mean(gamma_band[start:end])) if end <= len(gamma_band) else float(np.mean(gamma_band)),
                "psd_delta": psd_feats.get("delta", 0.0),
                "psd_theta": psd_feats.get("theta", 0.0),
                "psd_alpha": psd_feats.get("alpha", 0.0),
                "psd_beta": psd_feats.get("beta", 0.0),
                "psd_gamma": psd_feats.get("gamma", 0.0),
                "psd_total_power": psd_feats.get("total_power", 0.0),
            }
            feats.update(
                {
                    "attention": att_mean,
                    "meditation": med_mean,
                    "subject_id": subject_id,
                    "video_id": video_id,
                }
            )
            all_features.append(feats)
            all_windows.append(window)
            window_meta.append(
                {
                    "subject_id": subject_id,
                    "video_id": video_id,
                    "start_idx": start,
                    "end_idx": end,
                }
            )

    if not all_features:
        raise RuntimeError("No windows created. Check window size or sampling rate assumptions.")

    features_df = pd.DataFrame(all_features)
    features_df["alpha_theta_ratio"] = features_df["alpha"] / (features_df["theta"] + 1e-6)
    features_df["beta_theta_ratio"] = features_df["beta"] / (features_df["theta"] + 1e-6)

    energy_score = (
        (features_df["beta"] + features_df["gamma"]) / (features_df["theta"] + features_df["delta"] + 1e-6)
    )
    attention_norm = min_max_scale(features_df["attention"].values)
    meditation_norm = min_max_scale(features_df["meditation"].values)
    energy_score = energy_score + 0.5 * (attention_norm - meditation_norm)

    labels, thresholds = derive_energy_labels(energy_score)
    features_df["label"] = labels

    fatigue_norm = min_max_scale((features_df["theta"] + features_df["delta"]).values)
    features_df["sleep_duration"] = np.clip(4 + (1 - fatigue_norm) * 6, 4, 10)

    screen_time = 1 + attention_norm * 7 + (1 - meditation_norm) * 4
    features_df["screen_time"] = np.clip(screen_time, 1, 12)

    activity = 20 + min_max_scale(features_df["beta_theta_ratio"].values) * 60
    features_df["activity_level"] = np.clip(activity, 0, 100)

    windows_path = processed_dir / "filtered_windows.npz"
    np.savez_compressed(windows_path, windows=np.stack(all_windows))

    meta_path = processed_dir / "window_meta.csv"
    pd.DataFrame(window_meta).to_csv(meta_path, index=False)

    features_path = features_dir / "feature_set.csv"
    features_df.to_csv(features_path, index=False)

    thresholds_path = features_dir / "label_thresholds.json"
    save_json(thresholds, thresholds_path)

    return features_path, thresholds
