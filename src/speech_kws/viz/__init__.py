"""Visualization utilities for dataset EDA and model evaluation."""

from speech_kws.viz.dataset_eda import (
    plot_audio_quality_audit,
    plot_class_distribution,
    plot_minimal_pair_comparison,
    plot_noise_spectra,
    plot_snr_corruption_grid,
    plot_speaker_distribution,
)
from speech_kws.viz.eval_plots import (
    plot_filterbank_comparison,
    plot_latency_accuracy_pareto,
    plot_minimal_pair_confusion,
    plot_snr_curves,
)
from speech_kws.viz.style import (
    PALETTE,
    SPLIT_COLORS,
    apply_paper_style,
    save_figure,
)

__all__ = [
    "PALETTE",
    "SPLIT_COLORS",
    "apply_paper_style",
    "plot_audio_quality_audit",
    "plot_class_distribution",
    "plot_filterbank_comparison",
    "plot_latency_accuracy_pareto",
    "plot_minimal_pair_comparison",
    "plot_minimal_pair_confusion",
    "plot_noise_spectra",
    "plot_snr_corruption_grid",
    "plot_snr_curves",
    "plot_speaker_distribution",
    "save_figure",
]
