"""Generate publication figures and summary tables for Models 1-4 & Exp 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from speech_kws.eval.metrics import mcnemar_test
from speech_kws.viz.style import PALETTE, apply_paper_style

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATTERNS: dict[str, str] = {
    "gmm_hmm": "gmm_hmm_*",
    "mel_conformer": "mel_conformer_*",
    "sincnet_mel": "sincnet_conformer_mel_*",
    "sincnet_linear": "sincnet_conformer_linear_*",
    "whisper_tiny": "whisper_tiny_*",
}

MODEL_LABELS: dict[str, str] = {
    "gmm_hmm": "GMM-HMM (MFCC)",
    "mel_conformer": "Mel-Conformer",
    "sincnet_mel": "SincNet-Mel",
    "sincnet_linear": "SincNet-Linear",
    "whisper_tiny": "Whisper-tiny (50f Linear)",
}

MODEL_COLORS: dict[str, str] = {
    "gmm_hmm": PALETTE["slate"],
    "mel_conformer": PALETTE["blue"],
    "sincnet_mel": PALETTE["purple"],
    "sincnet_linear": PALETTE["amber"],
    "whisper_tiny": PALETTE["cyan"],
}

MODEL_PARAMS_K: dict[str, float] = {
    "gmm_hmm": 220.0,
    "mel_conformer": 364.0,
    "sincnet_mel": 364.2,
    "sincnet_linear": 364.2,
    "whisper_tiny": 39014.0,
}

TAP_SHORT_LABELS: dict[str, str] = {
    "frontend": "FE",
    "layer_0_mhsa": "L0\nMHSA",
    "layer_0_conv": "L0\nConv",
    "layer_1_mhsa": "L1\nMHSA",
    "layer_1_conv": "L1\nConv",
    "layer_2_mhsa": "L2\nMHSA",
    "layer_2_conv": "L2\nConv",
    "layer_3_mhsa": "L3\nMHSA",
    "layer_3_conv": "L3\nConv",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for publication figure generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Directory containing experiment run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "figures" / "results",
        help="Directory to save publication PNG figures and JSON tables.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG export resolution in DPI.",
    )
    return parser.parse_args(argv)


def discover_latest_runs(runs_root: Path) -> dict[str, Path]:
    """Locate the latest completed run directory for each model key."""
    found: dict[str, Path] = {}
    for key, pattern in MODEL_PATTERNS.items():
        candidates = sorted(
            p
            for p in runs_root.glob(pattern)
            if p.is_dir() and (p / "eval" / "eval_summary.json").is_file()
        )
        if candidates:
            found[key] = candidates[-1]
    return found


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _condition_map(eval_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["condition"]): row for row in eval_summary.get("conditions", [])
    }


def _extract_latency_b1_ms(eval_summary: dict[str, Any]) -> float | None:
    lat = eval_summary.get("latency_b1") or eval_summary.get("latency_b1_ms")
    if isinstance(lat, dict) and "median_ms" in lat:
        return float(lat["median_ms"])
    return None


def _plot_snr_robustness(
    evals: dict[str, dict[str, Any]],
    zero_shot: dict[str, Any] | None,
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 1: Side-by-side In-Domain and OOD DEMAND SNR curves."""
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    x_labels = ["Clean", "20", "10", "5", "0", "-5"]
    x_pos = np.arange(len(x_labels))
    domains = [
        ("indomain", "In-Domain Held-Out Noise (GSC)"),
        ("ood", "Unseen External Noise (DEMAND)"),
    ]

    for ax, (dom, title) in zip(axes, domains, strict=True):
        cond_keys = [
            "clean",
            f"{dom}_snr_20db",
            f"{dom}_snr_10db",
            f"{dom}_snr_5db",
            f"{dom}_snr_0db",
            f"{dom}_snr_m5db",
        ]
        for key in (
            "whisper_tiny",
            "mel_conformer",
            "sincnet_mel",
            "sincnet_linear",
            "gmm_hmm",
        ):
            if key not in evals:
                continue
            cmap = _condition_map(evals[key])
            ys = [
                100.0 * float(cmap[c]["accuracy"])
                for c in cond_keys
                if c in cmap
            ]
            if len(ys) != len(x_pos):
                continue
            linestyle = "--" if key == "sincnet_linear" else "-"
            marker = "s" if key == "whisper_tiny" else "o"
            ax.plot(
                x_pos,
                ys,
                marker=marker,
                linestyle=linestyle,
                linewidth=2.1,
                markersize=5.5,
                color=MODEL_COLORS[key],
                label=MODEL_LABELS[key],
            )

        if zero_shot:
            zs_x: list[int] = []
            zs_homo: list[float] = []
            zs_strict: list[float] = []
            for idx_c, ck in enumerate(cond_keys):
                if ck in zero_shot:
                    zs_x.append(idx_c)
                    zs_homo.append(
                        100.0 * float(zero_shot[ck]["homophone_acc"])
                    )
                    zs_strict.append(100.0 * float(zero_shot[ck]["strict_acc"]))
            if zs_x:
                ax.scatter(
                    zs_x,
                    zs_homo,
                    marker="^",
                    s=55,
                    color=PALETTE["emerald"],
                    zorder=5,
                    label="Whisper Zero-Shot (Homophone)",
                )
                ax.scatter(
                    zs_x,
                    zs_strict,
                    marker="v",
                    s=50,
                    color=PALETTE["red"],
                    zorder=5,
                    label="Whisper Zero-Shot (Strict)",
                )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("SNR (dB)")
        ax.set_title(title)
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.28)

    axes[0].set_ylabel("35-Class Test Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Accuracy Degradation Under Additive Noise (Models 1–4)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_sincnet_filterbank(
    mel_filters: dict[str, Any],
    lin_filters: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 2: Mel-Init vs Linear-Init SincNet cutoffs, bandwidths & JSD."""
    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))

    for col, (label, fdata, color) in enumerate(
        (
            ("SincNet Mel-Init", mel_filters, PALETTE["purple"]),
            ("SincNet Linear-Init", lin_filters, PALETTE["amber"]),
        )
    ):
        ax = axes[0, col]
        idx = np.arange(int(fdata["n_filters"]))
        c_init = np.asarray(fdata["init"]["center_hz"], dtype=np.float64)
        c_best = np.asarray(fdata["best"]["center_hz"], dtype=np.float64)
        f1_best = np.asarray(fdata["best"]["f1_hz"], dtype=np.float64)
        f2_best = np.asarray(fdata["best"]["f2_hz"], dtype=np.float64)

        ax.fill_between(
            idx,
            f1_best,
            f2_best,
            color=color,
            alpha=0.22,
            label="Learned passband [f1, f2]",
        )
        ax.plot(
            idx,
            c_init,
            "--",
            color=PALETTE["slate"],
            linewidth=1.6,
            label="Init center (Hz)",
        )
        ax.plot(
            idx,
            c_best,
            "-",
            color=color,
            linewidth=1.8,
            label="Learned center (Hz)",
        )
        ax.set_title(
            f"{label} (mean JSD = {fdata['best_jsd']['mean_jsd']:.3f})"
        )
        ax.set_xlabel("Filter Index (0–79)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_ylim(0, 8100)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.25)

    # Bottom-left: Passband width expansion boxplot
    ax_bw = axes[1, 0]
    bw_data = [
        mel_filters["init"]["bandwidth_hz"],
        mel_filters["best"]["bandwidth_hz"],
        lin_filters["init"]["bandwidth_hz"],
        lin_filters["best"]["bandwidth_hz"],
    ]
    bp = ax_bw.boxplot(
        bw_data,
        tick_labels=[
            "Mel\nInit",
            "Mel\nLearned",
            "Linear\nInit",
            "Linear\nLearned",
        ],
        patch_artist=True,
        showfliers=False,
    )
    box_colors = [
        PALETTE["slate"],
        PALETTE["purple"],
        PALETTE["slate"],
        PALETTE["amber"],
    ]
    for patch, col_c in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col_c)
        patch.set_alpha(0.65)
    ax_bw.set_ylabel("Passband Width f2 − f1 (Hz)")
    ax_bw.set_title("Bandwidth Expansion After 100 Epochs (3×–6× Wider)")
    ax_bw.grid(True, axis="y", alpha=0.25)

    # Bottom-right: Per-filter JSD drift comparison
    ax_jsd = axes[1, 1]
    idx = np.arange(int(mel_filters["n_filters"]))
    ax_jsd.plot(
        idx,
        mel_filters["best_jsd"]["per_filter_jsd"],
        color=PALETTE["purple"],
        linewidth=1.7,
        label=f"Mel-Init (mean {mel_filters['best_jsd']['mean_jsd']:.3f})",
    )
    ax_jsd.plot(
        idx,
        lin_filters["best_jsd"]["per_filter_jsd"],
        color=PALETTE["amber"],
        linewidth=1.7,
        label=f"Linear-Init (mean {lin_filters['best_jsd']['mean_jsd']:.3f})",
    )
    ax_jsd.set_xlabel("Filter Index (0–79)")
    ax_jsd.set_ylabel("Jensen-Shannon Distance (bits)")
    ax_jsd.set_title("Per-Filter Spectral Drift (JSD vs. Initialization)")
    ax_jsd.set_ylim(0, 1.05)
    ax_jsd.legend(loc="lower right", fontsize=8.5)
    ax_jsd.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_minimal_pairs(
    evals: dict[str, dict[str, Any]],
    mcnemar_summary: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 3: 'tree' -> 'three' confusion rate across Clean & 0 dB noise."""
    apply_paper_style()
    conds = [
        ("clean", "Clean"),
        ("indomain_snr_0db", "0 dB In-Domain"),
        ("ood_snr_0db", "0 dB OOD DEMAND"),
    ]
    model_order = [
        k
        for k in (
            "gmm_hmm",
            "mel_conformer",
            "sincnet_mel",
            "sincnet_linear",
            "whisper_tiny",
        )
        if k in evals
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(conds))
    width = 0.78 / max(1, len(model_order))

    for idx_m, key in enumerate(model_order):
        cmap = _condition_map(evals[key])
        vals: list[float] = []
        for ck, _ in conds:
            mp = cmap.get(ck, {}).get("minimal_pairs", {})
            pair = mp.get("tree_vs_three", {})
            vals.append(100.0 * float(pair.get("a_as_b_rate", 0.0)))
        offset = (idx_m - (len(model_order) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=MODEL_COLORS[key],
            label=MODEL_LABELS[key],
        )
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conds])
    ax.set_ylabel('"tree" Misclassified as "three" (%)')
    p_clean = mcnemar_summary.get("clean", {}).get("p_value")
    subtitle = (
        f" (Mel vs. SincNet-Mel Clean McNemar p={p_clean:.2e})"
        if isinstance(p_clean, float)
        else ""
    )
    ax.set_title(f'Minimal-Pair Confusion: "tree" → "three"{subtitle}')
    ax.set_ylim(0, 72)
    ax.legend(ncol=3, fontsize=8.2, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_exp3_probing(
    probing_runs: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 4: Layer-wise CCA/PWCCA sawtooth & Word vs Speaker crossover."""
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    first = next(iter(probing_runs.values()))
    taps = list(first["layers"].keys())
    x = np.arange(len(taps))
    x_labels = [TAP_SHORT_LABELS.get(t, t) for t in taps]

    # Left: Continuous PWCCA (MFCC sawtooth + PLP + LPCC on Mel & SincNet-Mel)
    ax0 = axes[0]
    for model_key, ls in (("mel_conformer", "-"), ("sincnet_mel", "--")):
        if model_key not in probing_runs:
            continue
        layers = probing_runs[model_key]["layers"]
        tag = "Mel" if model_key == "mel_conformer" else "SincNet"
        for feat, col, mk in (
            ("mfcc", PALETTE["blue"], "o"),
            ("plp", PALETTE["emerald"], "s"),
            ("lpcc", PALETTE["amber"], "^"),
        ):
            ys = [layers[t]["continuous"][feat]["pwcca"] for t in taps]
            ax0.plot(
                x,
                ys,
                linestyle=ls,
                marker=mk,
                linewidth=1.8,
                markersize=4.8,
                color=col,
                alpha=0.95 if ls == "-" else 0.75,
                label=f"{tag} {feat.upper()}",
            )
    ax0.set_xticks(x)
    ax0.set_xticklabels(x_labels, fontsize=8)
    ax0.set_ylabel("Projection-Weighted CCA (PWCCA)")
    ax0.set_title("Classical DSP Alignment (Post-Conv MFCC Sawtooth)")
    ax0.set_ylim(0.0, 1.02)
    ax0.legend(ncol=2, fontsize=7.8, loc="upper right")
    ax0.grid(True, alpha=0.25)

    # Right: Discrete Word-ID vs Speaker-ID crossover
    ax1 = axes[1]
    for model_key, ls in (
        ("mel_conformer", "-"),
        ("sincnet_mel", "--"),
        ("sincnet_linear", ":"),
    ):
        if model_key not in probing_runs:
            continue
        layers = probing_runs[model_key]["layers"]
        tag = MODEL_LABELS[model_key]
        word_acc = [100.0 * layers[t]["word_probe"]["task_acc"] for t in taps]
        spk_acc = [100.0 * layers[t]["speaker_probe"]["task_acc"] for t in taps]
        ax1.plot(
            x,
            word_acc,
            linestyle=ls,
            marker="o",
            linewidth=2.0,
            color=PALETTE["blue"],
            label=f"Word ID — {tag}",
        )
        ax1.plot(
            x,
            spk_acc,
            linestyle=ls,
            marker="s",
            linewidth=2.0,
            color=PALETTE["red"],
            label=f"Speaker ID — {tag}",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8)
    ax1.set_ylabel("Linear Probe Accuracy (%)")
    ax1.set_title("Speaker-ID Washout vs. Word-ID Emergence")
    ax1.set_ylim(0, 105)
    ax1.legend(ncol=2, fontsize=7.4, loc="lower left")
    ax1.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_accuracy_vs_latency(
    evals: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 5: Accuracy vs Single-Clip Latency (B=1) Pareto trade-off."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(8.6, 5.0))

    for key, ev in evals.items():
        lat_ms = _extract_latency_b1_ms(ev)
        if lat_ms is None:
            continue
        cmap = _condition_map(ev)
        clean_acc = 100.0 * float(cmap["clean"]["accuracy"])
        ood0_acc = 100.0 * float(cmap["ood_snr_0db"]["accuracy"])
        size = 65.0 + 35.0 * np.log10(max(MODEL_PARAMS_K[key], 10.0))

        ax.scatter(
            lat_ms,
            clean_acc,
            s=size,
            color=MODEL_COLORS[key],
            edgecolors="#0F172A",
            linewidth=1.0,
            zorder=4,
            label=f"{MODEL_LABELS[key]} ({lat_ms:.2f} ms)",
        )
        ax.scatter(
            lat_ms,
            ood0_acc,
            s=size * 0.72,
            color=MODEL_COLORS[key],
            marker="D",
            alpha=0.55,
            edgecolors="#0F172A",
            linewidth=0.8,
            zorder=3,
        )
        ax.plot(
            [lat_ms, lat_ms],
            [ood0_acc, clean_acc],
            color=MODEL_COLORS[key],
            linestyle=":",
            linewidth=1.2,
            alpha=0.65,
        )
        ax.annotate(
            MODEL_LABELS[key],
            (lat_ms, clean_acc),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.2,
            color="#0F172A",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Single-Clip Inference Latency, B=1 (ms, log scale)")
    ax.set_ylabel(
        "35-Class Test Accuracy (%) — Circle: Clean, Diamond: 0 dB OOD"
    )
    ax.set_title("On-Device Accuracy vs. Latency Trade-Off (Apple M5 Max)")
    ax.set_ylim(25, 102)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def compute_mcnemar_mel_vs_sincnet(
    mel_dir: Path, sinc_dir: Path
) -> dict[str, Any]:
    """Run paired McNemar's test between Mel-Conformer and SincNet-Mel."""
    out: dict[str, Any] = {}
    for cond in ("clean", "indomain_snr_0db", "ood_snr_0db"):
        p_mel = mel_dir / "eval" / f"preds_{cond}.npz"
        p_sinc = sinc_dir / "eval" / f"preds_{cond}.npz"
        if not (p_mel.is_file() and p_sinc.is_file()):
            continue
        d_mel = np.load(p_mel)
        d_sinc = np.load(p_sinc)
        out[cond] = mcnemar_test(
            d_mel["y_true"], d_mel["y_pred"], d_sinc["y_pred"]
        )
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Generate all 5 publication figures and summary_tables.json."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_latest_runs(args.runs_root)

    evals = {
        k: _load_json(p / "eval" / "eval_summary.json") for k, p in runs.items()
    }
    zero_shot: dict[str, Any] | None = None
    if "whisper_tiny" in runs:
        zs_path = runs["whisper_tiny"] / "zero_shot_summary.json"
        if zs_path.is_file():
            zero_shot = _load_json(zs_path)

    mcnemar_summary: dict[str, Any] = {}
    if "mel_conformer" in runs and "sincnet_mel" in runs:
        mcnemar_summary = compute_mcnemar_mel_vs_sincnet(
            runs["mel_conformer"], runs["sincnet_mel"]
        )

    generated: list[str] = []

    fig1 = args.output_dir / "fig1_snr_robustness.png"
    _plot_snr_robustness(evals, zero_shot, fig1, dpi=args.dpi)
    generated.append(str(fig1))

    if "sincnet_mel" in runs and "sincnet_linear" in runs:
        mel_f_path = runs["sincnet_mel"] / "sincnet_filters.json"
        lin_f_path = runs["sincnet_linear"] / "sincnet_filters.json"
        if mel_f_path.is_file() and lin_f_path.is_file():
            fig2 = args.output_dir / "fig2_sincnet_filterbank_drift.png"
            _plot_sincnet_filterbank(
                _load_json(mel_f_path),
                _load_json(lin_f_path),
                fig2,
                dpi=args.dpi,
            )
            generated.append(str(fig2))

    fig3 = args.output_dir / "fig3_minimal_pairs.png"
    _plot_minimal_pairs(evals, mcnemar_summary, fig3, dpi=args.dpi)
    generated.append(str(fig3))

    probing_runs: dict[str, dict[str, Any]] = {}
    for key in ("mel_conformer", "sincnet_mel", "sincnet_linear"):
        if key in runs:
            p_path = runs[key] / "probing_val" / "probing_summary.json"
            if p_path.is_file():
                probing_runs[key] = _load_json(p_path)
    if probing_runs:
        fig4 = args.output_dir / "fig4_exp3_probing.png"
        _plot_exp3_probing(probing_runs, fig4, dpi=args.dpi)
        generated.append(str(fig4))

    fig5 = args.output_dir / "fig5_accuracy_vs_latency.png"
    _plot_accuracy_vs_latency(evals, fig5, dpi=args.dpi)
    generated.append(str(fig5))

    summary_tables: dict[str, Any] = {
        "runs": {k: str(v) for k, v in runs.items()},
        "figures": generated,
        "mcnemar_mel_vs_sincnet_mel": mcnemar_summary,
        "latency_b1_ms": {
            k: _extract_latency_b1_ms(ev) for k, ev in evals.items()
        },
        "clean_and_0db_accuracy": {
            k: {
                cond: float(_condition_map(ev)[cond]["accuracy"])
                for cond in ("clean", "indomain_snr_0db", "ood_snr_0db")
                if cond in _condition_map(ev)
            }
            for k, ev in evals.items()
        },
    }
    tables_path = args.output_dir / "summary_tables.json"
    with tables_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_tables, fh, indent=2)

    print(f"Generated {len(generated)} figures in {args.output_dir}")
    return summary_tables


if __name__ == "__main__":
    main()
