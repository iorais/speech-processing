"""Reusable EDA visualizations shared between CLI export and Streamlit app."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from speech_kws.data.constants import (
    CLASSES_12,
    CLASSES_35,
    MINIMAL_PAIRS,
    SAMPLE_RATE,
)
from speech_kws.data.noise import mix_at_snr
from speech_kws.features.mel import extract_log_mel
from speech_kws.viz.style import PALETTE, SPLIT_COLORS, apply_paper_style

MINIMAL_PAIR_WORDS = {w for pair in MINIMAL_PAIRS for w in pair}


def plot_class_distribution(manifest_df: pd.DataFrame) -> plt.Figure:
    """Plot 35-class split counts and 12-class protocol composition."""
    apply_paper_style()
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    counts_35 = (
        manifest_df.groupby(["word", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(CLASSES_35)
    )
    for col in ("train", "val", "test"):
        if col not in counts_35.columns:
            counts_35[col] = 0
    counts_35["total"] = counts_35[["train", "val", "test"]].sum(axis=1)
    counts_35 = counts_35.sort_values("total", ascending=True)

    y = np.arange(len(counts_35))
    train_v = counts_35["train"].to_numpy()
    val_v = counts_35["val"].to_numpy()
    test_v = counts_35["test"].to_numpy()

    ax_left.barh(
        y, train_v, color=SPLIT_COLORS["train"], label="Train", height=0.72
    )
    ax_left.barh(
        y,
        val_v,
        left=train_v,
        color=SPLIT_COLORS["val"],
        label="Val",
        height=0.72,
    )
    ax_left.barh(
        y,
        test_v,
        left=train_v + val_v,
        color=SPLIT_COLORS["test"],
        label="Test",
        height=0.72,
    )

    ax_left.set_yticks(y)
    yticklabels = [
        f"{w} *" if w in MINIMAL_PAIR_WORDS else w for w in counts_35.index
    ]
    ax_left.set_yticklabels(yticklabels)
    for tick, word in zip(
        ax_left.get_yticklabels(), counts_35.index, strict=True
    ):
        if word in ("tree", "three"):
            tick.set_color(PALETTE["red"])
            tick.set_fontweight("bold")
        elif word in MINIMAL_PAIR_WORDS:
            tick.set_color(PALETTE["amber"])
            tick.set_fontweight("bold")

    ax_left.set_xlabel("Utterance Count")
    ax_left.set_title(
        "35-Class GSC v2 Distribution (* = Tracked Minimal Pairs)"
    )
    ax_left.legend(loc="lower right")

    # Right panel: 12-class raw utterance breakdown (excluding silence)
    ordered_12 = [c for c in CLASSES_12 if c != "silence"]
    counts_12 = (
        manifest_df.groupby(["label_12_name", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(ordered_12)
        .fillna(0)
    )
    y12 = np.arange(len(ordered_12))
    tr12 = counts_12.get("train", pd.Series(0, index=ordered_12)).to_numpy()
    va12 = counts_12.get("val", pd.Series(0, index=ordered_12)).to_numpy()
    te12 = counts_12.get("test", pd.Series(0, index=ordered_12)).to_numpy()

    ax_right.barh(y12, tr12, color=SPLIT_COLORS["train"], height=0.62)
    ax_right.barh(y12, va12, left=tr12, color=SPLIT_COLORS["val"], height=0.62)
    ax_right.barh(
        y12, te12, left=tr12 + va12, color=SPLIT_COLORS["test"], height=0.62
    )
    ax_right.set_yticks(y12)
    ax_right.set_yticklabels(ordered_12)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Raw Utterance Count (Before 12-Class Rebalancing)")
    ax_right.set_title("12-Class Protocol Composition (25 Words -> 'unknown')")

    total_n = len(manifest_df)
    unk_n = int((manifest_df["label_12_name"] == "unknown").sum())
    ax_right.text(
        0.97,
        0.04,
        f"'unknown' = {unk_n:,} / {total_n:,} "
        f"({100 * unk_n / max(total_n, 1):.1f}%)\n"
        "Balanced sampler holds unknown=10%, silence=10%",
        transform=ax_right.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
        },
    )

    fig.tight_layout()
    return fig


def plot_speaker_distribution(
    manifest_df: pd.DataFrame, min_probe_clips: int = 4
) -> plt.Figure:
    """Plot utterances-per-speaker across splits and probe eligibility."""
    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    spk_counts = (
        manifest_df.groupby(["split", "speaker_id"])
        .size()
        .reset_index(name="n_clips")
    )
    bins = np.arange(1, min(int(spk_counts["n_clips"].max()) + 2, 120), 2)
    if len(bins) < 4:
        bins = np.arange(1, int(spk_counts["n_clips"].max()) + 2, 1)

    for split in ("train", "val", "test"):
        vals = spk_counts.loc[
            spk_counts["split"] == split, "n_clips"
        ].to_numpy()
        vals_clipped = np.clip(vals, bins[0], bins[-1])
        ax1.hist(
            vals_clipped,
            bins=bins,
            alpha=0.55,
            density=True,
            color=SPLIT_COLORS[split],
            label=f"{split} ({len(vals):,} spk)",
            edgecolor="white",
            linewidth=0.4,
        )
    ax1.axvline(
        min_probe_clips, color=PALETTE["red"], linestyle="--", linewidth=1.3
    )
    ax1.set_xlabel("Utterances per Speaker (clipped at 120)")
    ax1.set_ylabel("Density")
    ax1.set_title("Utterances per Speaker Across Disjoint Splits")
    ax1.legend()

    # Right panel: Speaker count and probe eligibility per split
    splits = ["train", "val", "test"]
    total_spks = []
    eligible_spks = []
    for sp in splits:
        vals = spk_counts.loc[spk_counts["split"] == sp, "n_clips"].to_numpy()
        total_spks.append(len(vals))
        eligible_spks.append(int(np.sum(vals >= min_probe_clips)))

    x = np.arange(len(splits))
    w = 0.36
    b1 = ax2.bar(
        x - w / 2,
        total_spks,
        width=w,
        color=PALETTE["slate"],
        label="All speakers",
    )
    b2 = ax2.bar(
        x + w / 2,
        eligible_spks,
        width=w,
        color=PALETTE["purple"],
        label=f"Probe-eligible (>={min_probe_clips} clips)",
    )
    ax2.bar_label(b1, padding=3, fontsize=8)
    ax2.bar_label(b2, padding=3, fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.upper() for s in splits])
    ax2.set_ylabel("Unique Speakers")
    ax2.set_title("Speaker Counts & Within-Split Speaker Probe Eligibility")
    ax2.legend()

    fig.tight_layout()
    return fig


def plot_audio_quality_audit(
    manifest_df: pd.DataFrame, rms_stats_df: pd.DataFrame
) -> plt.Figure:
    """Plot clip duration, zero-padding rate, RMS energy, and peak level."""
    apply_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Duration histogram & < 1.0s padding rate
    durations = manifest_df["duration_sec"].to_numpy()
    exact_1s = int(np.sum(np.isclose(durations, 1.0, atol=1e-3)))
    shorter_n = len(durations) - exact_1s
    axes[0].hist(
        durations,
        bins=40,
        color=PALETTE["blue"],
        edgecolor="white",
        linewidth=0.4,
    )
    axes[0].axvline(1.0, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Duration (seconds)")
    axes[0].set_ylabel("Clip Count")
    axes[0].set_title(
        f"Clip Duration ({100 * shorter_n / max(len(durations), 1):.1f}% "
        "shorter than 1.0 s)"
    )

    # Panel 2: RMS energy in dBFS
    rms_db = rms_stats_df["rms_dbfs"].to_numpy()
    axes[1].hist(
        rms_db,
        bins=40,
        color=PALETTE["emerald"],
        edgecolor="white",
        linewidth=0.4,
    )
    axes[1].axvline(
        np.median(rms_db), color=PALETTE["dark"], linestyle="--", linewidth=1.2
    )
    axes[1].set_xlabel("RMS Level (dBFS)")
    axes[1].set_ylabel("Sampled Clip Count")
    axes[1].set_title(
        f"RMS Energy Distribution (median {np.median(rms_db):.1f} dBFS)"
    )

    # Panel 3: Peak amplitude (clipping check)
    peaks = rms_stats_df["peak_abs"].to_numpy()
    clipped_pct = 100.0 * float(np.mean(peaks >= 0.999))
    axes[2].hist(
        peaks, bins=40, color=PALETTE["amber"], edgecolor="white", linewidth=0.4
    )
    axes[2].axvline(0.999, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    axes[2].set_xlabel("Peak Normalized Amplitude |x|_max")
    axes[2].set_ylabel("Sampled Clip Count")
    axes[2].set_title(
        f"Peak Amplitude Audit ({clipped_pct:.2f}% near clipping)"
    )

    fig.tight_layout()
    return fig


def plot_minimal_pair_comparison(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    label_a: str = "tree",
    label_b: str = "three",
    sr: int = SAMPLE_RATE,
) -> plt.Figure:
    """Compare waveforms, 0-8 kHz PSD, and 101-frame Log-Mel spectrograms."""
    apply_paper_style()
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 9.2))
    t = np.arange(len(wav_a), dtype=np.float32) / sr

    for col, (wav, lbl, color) in enumerate(
        ((wav_a, label_a, PALETTE["blue"]), (wav_b, label_b, PALETTE["purple"]))
    ):
        # Row 0: Waveform
        axes[0, col].plot(t, wav, color=color, linewidth=0.7)
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].set_xlabel("Time (s)")
        axes[0, col].set_ylabel("Amplitude")
        axes[0, col].set_title(f'Waveform: "{lbl}"')

        # Row 1: Welch PSD across 0-8 kHz highlighting formants vs fricatives
        freqs, psd = signal.welch(wav, fs=sr, nperseg=512, noverlap=256)
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-12))
        axes[1, col].axvspan(
            300,
            3500,
            color=PALETTE["emerald"],
            alpha=0.12,
            label="Formants (0.3-3.5k)",
        )
        axes[1, col].axvspan(
            4000,
            8000,
            color=PALETTE["amber"],
            alpha=0.14,
            label="Fricatives (4-8k)",
        )
        axes[1, col].plot(freqs, psd_db, color=color, linewidth=1.4)
        axes[1, col].set_xlim(0, sr / 2)
        axes[1, col].set_xlabel("Frequency (Hz)")
        axes[1, col].set_ylabel("PSD (dB/Hz)")
        axes[1, col].set_title(f'Power Spectral Density: "{lbl}"')
        axes[1, col].legend(loc="upper right", fontsize=7.5)

        # Row 2: 101-frame Log-Mel spectrogram
        mel = extract_log_mel(wav, sample_rate=sr)  # (101, 80)
        im = axes[2, col].imshow(
            mel.T,
            origin="lower",
            aspect="auto",
            extent=[0.0, len(wav) / sr, 0, mel.shape[1]],
            cmap="magma",
        )
        axes[2, col].set_xlabel("Time (s)")
        axes[2, col].set_ylabel("Mel Bin (0-79)")
        axes[2, col].set_title(f'Log-Mel (101x80): "{lbl}"')
        fig.colorbar(im, ax=axes[2, col], fraction=0.046, pad=0.03)

    fig.tight_layout()
    return fig


def plot_snr_corruption_grid(
    clean_wav: np.ndarray,
    noise_wav: np.ndarray,
    word_label: str,
    noise_label: str,
    snr_levels: Sequence[float | None] = (None, 20.0, 10.0, 0.0, -5.0),
    sr: int = SAMPLE_RATE,
) -> plt.Figure:
    """Visualize waveform and Log-Mel masking across SNR levels."""
    apply_paper_style()
    n_cols = len(snr_levels)
    fig, axes = plt.subplots(
        2, n_cols, figsize=(3.2 * n_cols, 5.8), squeeze=False
    )
    t = np.arange(len(clean_wav), dtype=np.float32) / sr

    waves: list[np.ndarray] = []
    mels: list[np.ndarray] = []
    for snr in snr_levels:
        w = (
            clean_wav
            if snr is None
            else mix_at_snr(clean_wav, noise_wav, snr_db=float(snr))
        )
        waves.append(w)
        mels.append(extract_log_mel(w, sample_rate=sr))

    vmin = min(float(np.percentile(m, 2)) for m in mels)
    vmax = max(float(np.percentile(m, 99.5)) for m in mels)

    for col, (snr, wav, mel) in enumerate(
        zip(snr_levels, waves, mels, strict=True)
    ):
        title = "Clean" if snr is None else f"{snr:g} dB SNR"
        axes[0, col].plot(t, wav, color=PALETTE["blue"], linewidth=0.55)
        axes[0, col].set_title(f'"{word_label}" | {title}')
        axes[0, col].set_xlabel("Time (s)")
        if col == 0:
            axes[0, col].set_ylabel("Amplitude")

        im = axes[1, col].imshow(
            mel.T,
            origin="lower",
            aspect="auto",
            extent=[0.0, len(clean_wav) / sr, 0, mel.shape[1]],
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        axes[1, col].set_xlabel("Time (s)")
        if col == 0:
            axes[1, col].set_ylabel("Mel Bin")
        if col == n_cols - 1:
            fig.colorbar(im, ax=axes[1, col], fraction=0.05, pad=0.04)

    fig.suptitle(
        f'Additive Noise Degradation ("{word_label}" + {noise_label})',
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_noise_spectra(
    noise_bank: dict[str, np.ndarray],
    noise_manifest: dict[str, Any],
    sr: int = SAMPLE_RATE,
) -> plt.Figure:
    """Compare Welch PSD profiles across train, in-domain, and DEMAND OOD."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    partition_styles = {
        "train": ("-", PALETTE["blue"], "Train GSC"),
        "test_indomain": ("--", PALETTE["emerald"], "Held-out GSC"),
        "test_ood": (":", PALETTE["red"], "Unseen DEMAND"),
    }
    colors_by_idx = [
        PALETTE["blue"],
        PALETTE["cyan"],
        PALETTE["slate"],
        PALETTE["purple"],
        PALETTE["emerald"],
        PALETTE["amber"],
        PALETTE["red"],
        PALETTE["dark"],
    ]

    for idx, entry in enumerate(noise_manifest["entries"]):
        nid = entry["noise_id"]
        part = entry["partition"]
        audio = noise_bank[nid]
        # Normalize to unit RMS so spectral shapes are directly comparable.
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        normed = audio / max(rms, 1e-8)
        freqs, psd = signal.welch(normed, fs=sr, nperseg=1024, noverlap=512)
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-12))

        ls, _, part_label = partition_styles.get(
            part, ("-", PALETTE["slate"], part)
        )
        ax.plot(
            freqs,
            psd_db,
            linestyle=ls,
            color=colors_by_idx[idx % len(colors_by_idx)],
            linewidth=1.8,
            label=f"[{part_label}] {nid} ({entry['duration_sec']:.0f}s)",
        )

    ax.axvspan(4000, 8000, color=PALETTE["amber"], alpha=0.08)
    ax.text(
        6000,
        ax.get_ylim()[1] - 3 if ax.get_ylim()[1] > -100 else -15,
        "4-8 kHz Fricative Band",
        ha="center",
        va="top",
        fontsize=8.5,
        color=PALETTE["amber"],
        fontweight="bold",
    )
    ax.set_xlim(0, sr / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized PSD (dB/Hz, unit-RMS noise)")
    ax.set_title(
        "Spectral Profiles Across Noise Partitions "
        "(Train vs. Held-Out GSC vs. DEMAND)"
    )
    ax.legend(loc="lower left", ncol=2, fontsize=8)

    fig.tight_layout()
    return fig
