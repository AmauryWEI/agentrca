"""Hand-crafted window features for the LightGBM baseline (vectorised over windows)."""

from __future__ import annotations

import numpy as np

BASE_STATISTICS = (
    "mean",
    "std",
    "min",
    "max",
    "median",
    "q10",
    "q25",
    "q75",
    "q90",
    "iqr",
    "range",
    "first",
    "last",
    "delta",
    "slope",
    "mean_abs_step",
    "max_abs_step",
    "lag1_autocorr",
)
FREQUENCY_STATISTICS = ("fft_total_energy", "fft_low_energy", "fft_high_energy", "fft_high_low_ratio")


def feature_names(signal_names: list[str], *, add_frequency_features: bool) -> list[str]:
    statistics = BASE_STATISTICS + (FREQUENCY_STATISTICS if add_frequency_features else ())
    return [f"{signal}__{stat}" for stat in statistics for signal in signal_names]


def _lag1_autocorr(values: np.ndarray) -> np.ndarray:
    left = values[:, :-1]
    right = values[:, 1:]
    left_c = left - left.mean(axis=1, keepdims=True)
    right_c = right - right.mean(axis=1, keepdims=True)
    numerator = np.sum(left_c * right_c, axis=1)
    denominator = np.sqrt(np.sum(left_c**2, axis=1) * np.sum(right_c**2, axis=1))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def window_features(windows: np.ndarray, *, add_frequency_features: bool) -> np.ndarray:
    """Per-signal statistics for windows of shape (N, T, M); returns (N, S * M), statistic-major."""
    values = np.asarray(windows, dtype=np.float64)
    n_windows, n_steps, _ = values.shape
    diffs = np.diff(values, axis=1)
    mean = values.mean(axis=1)

    time = np.arange(n_steps, dtype=np.float64)
    centered_time = time - time.mean()
    slopes = np.einsum("t,ntm->nm", centered_time, values - mean[:, None, :]) / np.sum(centered_time**2)
    q10, q25, q75, q90 = np.quantile(values, [0.10, 0.25, 0.75, 0.90], axis=1)
    vmin = values.min(axis=1)
    vmax = values.max(axis=1)

    stats = [
        mean,
        values.std(axis=1),
        vmin,
        vmax,
        np.median(values, axis=1),
        q10,
        q25,
        q75,
        q90,
        q75 - q25,
        vmax - vmin,
        values[:, 0],
        values[:, -1],
        values[:, -1] - values[:, 0],
        slopes,
        np.abs(diffs).mean(axis=1),
        np.abs(diffs).max(axis=1),
        _lag1_autocorr(values),
    ]
    if add_frequency_features:
        power = np.abs(np.fft.rfft(values - mean[:, None, :], axis=1)) ** 2
        non_dc = power[:, 1:]
        split = max(1, non_dc.shape[1] // 3)
        low = non_dc[:, :split].sum(axis=1)
        high = non_dc[:, split:].sum(axis=1)
        ratio = np.divide(high, low, out=np.zeros_like(high), where=low > 0)
        stats.extend([non_dc.sum(axis=1), low, high, ratio])
    return np.stack(stats, axis=1).reshape(n_windows, -1).astype(np.float32)
