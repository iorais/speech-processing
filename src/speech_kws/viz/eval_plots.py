"""Reusable plots for SNR curves, filterbanks, and latency-accuracy Pareto."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

from speech_kws.viz.style import PALETTE, apply_paper_style


def plot_snr_curves(
    snr_df_dict: dict[str, tuple[Sequence[str], Sequence[float]]],
    title: str = "Accuracy Degradation Under Additive Noise",
) -> plt.Figure:
    """Plot accuracy vs. SNR curves across models."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = list(PALETTE.values())
    for idx, (model_name, (labels, accs)) in enumerate(snr_df_dict.items()):
        x = np.arange(len(labels))
        ax.plot(
            x,
            [100.0 * a for a in accs],
            marker="o",
            linewidth=2.0,
            color=colors[idx % len(colors)],
            label=model_name,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlabel("Condition / SNR")
    ax.set_title(title)
    ax.set_ylim(0, 102)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_minimal_pair_confusion(
    cm: np.ndarray,
    class_names: Sequence[str],
    focus_words: Sequence[str] = (
        "tree",
        "three",
        "two",
        "no",
        "go",
        "on",
        "off",
    ),
    title: str = "Minimal-Pair Confusion Subset (%)",
) -> plt.Figure:
    """Plot row-normalized confusion matrix subset focused on minimal pairs."""
    apply_paper_style()
    name_to_idx = {c: i for i, c in enumerate(class_names)}
    selected = [w for w in focus_words if w in name_to_idx]
    idx = [name_to_idx[w] for w in selected]
    sub_cm = np.asarray(cm, dtype=np.float64)[np.ix_(idx, idx)]
    row_sums = np.asarray(cm, dtype=np.float64)[idx].sum(axis=1, keepdims=True)
    sub_pct = 100.0 * np.divide(sub_cm, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(sub_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(selected)))
    ax.set_yticks(np.arange(len(selected)))
    ax.set_xticklabels(selected, rotation=30, ha="right")
    ax.set_yticklabels(selected)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(selected)):
        for j in range(len(selected)):
            val = sub_pct[i, j]
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color="white" if val > 50 else "#0F172A",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_filterbank_comparison(
    f1_init: np.ndarray,
    f2_init: np.ndarray,
    f1_learned: np.ndarray,
    f2_learned: np.ndarray,
    jsd_per_filter: np.ndarray | None = None,
) -> plt.Figure:
    """Compare initial vs. learned SincNet cutoffs and per-filter JSD drift."""
    apply_paper_style()
    ncols = 2 if jsd_per_filter is not None else 1
    fig, axes = plt.subplots(
        1, ncols, figsize=(6.5 * ncols, 5.0), squeeze=False
    )

    idx = np.arange(len(f1_init))
    ax0 = axes[0, 0]
    ax0.plot(
        idx,
        0.5 * (f1_init + f2_init),
        "--",
        color=PALETTE["slate"],
        label="Init center (Hz)",
    )
    ax0.plot(
        idx,
        0.5 * (f1_learned + f2_learned),
        "-",
        color=PALETTE["purple"],
        label="Learned center (Hz)",
    )
    ax0.fill_between(
        idx,
        f1_learned,
        f2_learned,
        color=PALETTE["purple"],
        alpha=0.18,
        label="Learned [f1, f2]",
    )
    ax0.set_xlabel("Filter Index")
    ax0.set_ylabel("Frequency (Hz)")
    ax0.set_title("SincNet Cutoff Evolution vs. Initialization")
    ax0.legend()

    if jsd_per_filter is not None:
        ax1 = axes[0, 1]
        ax1.bar(idx, jsd_per_filter, color=PALETTE["blue"], width=0.8)
        ax1.axhline(
            float(np.mean(jsd_per_filter)),
            color=PALETTE["red"],
            linestyle="--",
            label=f"Mean JSD = {np.mean(jsd_per_filter):.4f}",
        )
        ax1.set_xlabel("Filter Index")
        ax1.set_ylabel("Jensen-Shannon Distance")
        ax1.set_title("Per-Filter Frequency Response Drift (JSD)")
        ax1.legend()

    fig.tight_layout()
    return fig


def plot_latency_accuracy_pareto(
    records: Sequence[dict[str, float | str]],
    title: str = "Clean Accuracy vs. On-Device Inference Latency",
) -> plt.Figure:
    """Plot clean accuracy (%) against median inference latency (ms)."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = list(PALETTE.values())
    for idx, rec in enumerate(records):
        lat = float(rec["latency_ms"])
        acc = 100.0 * float(rec["accuracy"])
        name = str(rec["model"])
        ax.scatter(lat, acc, s=110, color=colors[idx % len(colors)], zorder=3)
        ax.annotate(
            name,
            (lat, acc),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=8.5,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Per-Clip Latency (ms, log scale)")
    ax.set_ylabel("Clean Accuracy (%)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
