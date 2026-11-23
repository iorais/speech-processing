"""Evaluation metrics, filterbank JSD drift, and unified SNR eval runner."""

from speech_kws.eval.jsd import filterbank_jsd
from speech_kws.eval.metrics import (
    benchmark_latency,
    compute_classification_metrics,
    mcnemar_test,
)
from speech_kws.eval.runner import KWSModelAdapter, evaluate_snr_grid

__all__ = [
    "KWSModelAdapter",
    "benchmark_latency",
    "compute_classification_metrics",
    "evaluate_snr_grid",
    "filterbank_jsd",
    "mcnemar_test",
]
