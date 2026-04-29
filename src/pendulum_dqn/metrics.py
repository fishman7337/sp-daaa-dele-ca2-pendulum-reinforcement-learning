"""Metrics for comparing training histories."""

from __future__ import annotations

import numpy as np


def area_under_curve(values: list[float] | np.ndarray) -> float:
    """Area under a reward curve using unit episode spacing."""

    arr = np.asarray(values, dtype=np.float32)
    if arr.size < 2:
        return 0.0
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(arr, dx=1))


def auc(values: list[float] | np.ndarray) -> float:
    """Backward-compatible alias for `area_under_curve`."""

    return area_under_curve(values)


def moving_average(values: list[float] | np.ndarray, window: int = 10) -> np.ndarray:
    """Compute a trailing moving average with partial windows during warm-up."""

    if window <= 0:
        raise ValueError("window must be positive.")

    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.asarray([], dtype=np.float32)

    cumulative = np.cumsum(arr, dtype=np.float64)
    cumulative[window:] = cumulative[window:] - cumulative[:-window]
    counts = np.minimum(np.arange(1, arr.size + 1), window)
    return (cumulative / counts).astype(np.float32)


def summarize_rewards(values: list[float] | np.ndarray, final_k: int = 20) -> dict[str, float]:
    """Summarize an episode reward series for model comparison."""

    if final_k <= 0:
        raise ValueError("final_k must be positive.")

    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return {
            "episodes": 0.0,
            "final_k_mean": float("nan"),
            "std": float("nan"),
            "best": float("nan"),
            "auc": 0.0,
        }

    tail = arr[-final_k:]
    return {
        "episodes": float(arr.size),
        "final_k_mean": float(np.mean(tail)),
        "std": float(np.std(arr)),
        "best": float(np.max(arr)),
        "auc": area_under_curve(arr),
    }


def summarise_rewards(values: list[float] | np.ndarray, final_k: int = 20) -> dict[str, float]:
    """British-English alias for `summarize_rewards`."""

    return summarize_rewards(values, final_k=final_k)
