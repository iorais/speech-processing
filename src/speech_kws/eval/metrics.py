"""Classification, minimal-pair, McNemar significance, and latency metrics."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score

from speech_kws.data.constants import MINIMAL_PAIRS


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, confusion matrix, and minimal-pair stats."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(
            f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}"
        )

    n_classes = len(class_names)
    if len(yt) == 0:
        accuracy = 0.0
        macro_f1 = 0.0
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    else:
        accuracy = float(np.mean(yt == yp))
        macro_f1 = float(
            f1_score(
                yt,
                yp,
                labels=list(range(n_classes)),
                average="macro",
                zero_division=0,
            )
        )
        cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))

    per_class_acc: dict[str, float | None] = {}
    for idx, cname in enumerate(class_names):
        total = int(cm[idx].sum())
        per_class_acc[cname] = (
            float(cm[idx, idx] / total) if total > 0 else None
        )

    name_to_idx = {name: i for i, name in enumerate(class_names)}
    minimal_pair_stats: dict[str, dict[str, Any]] = {}
    for word_a, word_b in MINIMAL_PAIRS:
        if word_a not in name_to_idx or word_b not in name_to_idx:
            continue
        ia = name_to_idx[word_a]
        ib = name_to_idx[word_b]
        sup_a = int(cm[ia].sum())
        sup_b = int(cm[ib].sum())
        a_as_b = int(cm[ia, ib])
        b_as_a = int(cm[ib, ia])
        minimal_pair_stats[f"{word_a}_vs_{word_b}"] = {
            "word_a": word_a,
            "word_b": word_b,
            "support_a": sup_a,
            "support_b": sup_b,
            "acc_a": float(cm[ia, ia] / sup_a) if sup_a > 0 else None,
            "acc_b": float(cm[ib, ib] / sup_b) if sup_b > 0 else None,
            "a_as_b_count": a_as_b,
            "a_as_b_rate": float(a_as_b / sup_a) if sup_a > 0 else None,
            "b_as_a_count": b_as_a,
            "b_as_a_rate": float(b_as_a / sup_b) if sup_b > 0 else None,
        }

    return {
        "num_samples": int(len(yt)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "minimal_pairs": minimal_pair_stats,
    }


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Run paired McNemar's test on correctness indicators of two models."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError(
            "y_true, pred_a, and pred_b must have identical shapes."
        )

    a_ok = pa == yt
    b_ok = pb == yt
    n_a_only = int(np.sum(a_ok & ~b_ok))
    n_b_only = int(np.sum(~a_ok & b_ok))
    n_disc = n_a_only + n_b_only

    if n_disc == 0:
        return {
            "n_a_only_correct": 0,
            "n_b_only_correct": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "exact": True,
        }

    if n_disc < 25:
        res = stats.binomtest(
            k=min(n_a_only, n_b_only),
            n=n_disc,
            p=0.5,
            alternative="two-sided",
        )
        return {
            "n_a_only_correct": n_a_only,
            "n_b_only_correct": n_b_only,
            "statistic": float(min(n_a_only, n_b_only)),
            "p_value": float(res.pvalue),
            "exact": True,
        }

    continuity_diff = max(0.0, abs(n_a_only - n_b_only) - 1.0)
    chi2_stat = (continuity_diff**2) / n_disc
    p_value = float(stats.chi2.sf(chi2_stat, df=1))
    return {
        "n_a_only_correct": n_a_only,
        "n_b_only_correct": n_b_only,
        "statistic": float(chi2_stat),
        "p_value": p_value,
        "exact": False,
    }


def benchmark_latency(
    fn: Callable[[], Any],
    warmup: int = 5,
    trials: int = 50,
    sync_mps: bool = True,
) -> dict[str, float | int]:
    """Measure per-call latency in milliseconds with MPS synchronization."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")

    use_mps_sync = (
        sync_mps and torch.backends.mps.is_available() and hasattr(torch, "mps")
    )

    for _ in range(warmup):
        fn()
        if use_mps_sync:
            torch.mps.synchronize()

    timings_ms: list[float] = []
    for _ in range(trials):
        if use_mps_sync:
            torch.mps.synchronize()
        t0 = time.perf_counter()
        fn()
        if use_mps_sync:
            torch.mps.synchronize()
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "trials": int(trials),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }
