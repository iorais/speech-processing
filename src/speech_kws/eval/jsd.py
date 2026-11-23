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
    p_raw = np.maximum(np.asarray(init_mag, dtype=np.float64), 0.0) + eps
    q_raw = np.maximum(np.asarray(learned_mag, dtype=np.float64), 0.0) + eps
    if p_raw.shape != q_raw.shape:
        raise ValueError(
            f"Filterbank shape mismatch: {p_raw.shape} vs {q_raw.shape}"
        )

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
