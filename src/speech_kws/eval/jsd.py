"""Filterbank drift via Jensen-Shannon Distance (Anderson et al., 2023)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon


def filterbank_jsd(
    init_mag: np.ndarray,
    learned_mag: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute per-filter and summary Jensen-Shannon Distance (base 2)."""
    init_arr = np.asarray(init_mag, dtype=np.float64)
    learned_arr = np.asarray(learned_mag, dtype=np.float64)
    if not (np.all(np.isfinite(init_arr)) and np.all(np.isfinite(learned_arr))):
        raise ValueError("Filterbank inputs must be finite (no NaN or Inf).")
    if init_arr.shape != learned_arr.shape:
        raise ValueError(
            f"Shape mismatch: {init_arr.shape} vs {learned_arr.shape}"
        )
    p_raw = np.maximum(init_arr, 0.0) + eps
    q_raw = np.maximum(learned_arr, 0.0) + eps

    p_dist = p_raw / np.sum(p_raw, axis=-1, keepdims=True)
    q_dist = q_raw / np.sum(q_raw, axis=-1, keepdims=True)

    per_filter = np.asarray(
        jensenshannon(p_dist, q_dist, base=2.0, axis=-1), dtype=np.float64
    )
    per_filter = np.nan_to_num(per_filter, nan=0.0)

    return {
        "per_filter_jsd": per_filter,
        "mean_jsd": float(np.mean(per_filter)),
        "median_jsd": float(np.median(per_filter)),
        "max_jsd": float(np.max(per_filter)),
    }
