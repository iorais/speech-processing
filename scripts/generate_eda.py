"""Generate EDA summary stats and export all 6 EDA figures (.png + .svg)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from rich.console import Console

matplotlib.use("Agg")

from speech_kws.data.constants import SAMPLE_RATE
from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.noise import extract_noise_slice, load_noise_bank
from speech_kws.data.ram_cache import load_wav_int16_fixed
from speech_kws.viz import (
    plot_audio_quality_audit,
    plot_class_distribution,
    plot_minimal_pair_comparison,
    plot_noise_spectra,
    plot_snr_corruption_grid,
    plot_speaker_distribution,
    save_figure,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for EDA statistics and figure export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures/eda"))
    return parser.parse_args()


def _compute_rms_stats(
    manifest_df: pd.DataFrame,
    data_root: Path,
    sample_n: int = 12000,
    seed: int = 20261122,
) -> pd.DataFrame:
    cache_path = data_root / "cache" / "test_int16.npy"
    val_cache = data_root / "cache" / "val_int16.npy"
    gsc_dir = data_root / "raw" / "speech_commands_v0.02"

    rows: list[dict[str, Any]] = []
    if cache_path.is_file() and val_cache.is_file():
        for split, npy_file in (("val", val_cache), ("test", cache_path)):
            arr = np.load(npy_file, mmap_mode="r")
            sub = manifest_df[manifest_df["split"] == split].reset_index(
                drop=True
            )
            chunk = 2000
            for start in range(0, len(arr), chunk):
                blk = arr[start : start + chunk].astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean(blk * blk, axis=1))
                rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
                peaks = np.max(np.abs(blk), axis=1)
                for offset in range(len(blk)):
                    rows.append(
                        {
                            "split": split,
                            "word": sub.iloc[start + offset]["word"],
                            "rms_dbfs": float(rms_db[offset]),
                            "peak_abs": float(peaks[offset]),
                        }
                    )
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(
            len(manifest_df),
            size=min(sample_n, len(manifest_df)),
            replace=False,
        )
        for i in idx:
            row = manifest_df.iloc[int(i)]
            wav = (
                load_wav_int16_fixed(gsc_dir / row["rel_path"]).astype(
                    np.float32
                )
                / 32768.0
            )
            rms = float(np.sqrt(np.mean(wav * wav)))
            rows.append(
                {
                    "split": row["split"],
                    "word": row["word"],
                    "rms_dbfs": float(20.0 * np.log10(max(rms, 1e-8))),
                    "peak_abs": float(np.max(np.abs(wav))),
                }
            )
    return pd.DataFrame(rows)


def _pick_representative_clip(
    manifest_df: pd.DataFrame,
    gsc_dir: Path,
    word: str,
    split: str = "test",
) -> tuple[np.ndarray, str]:
    sub = manifest_df[
        (manifest_df["split"] == split) & (manifest_df["word"] == word)
    ]
    full_1s = sub[np.isclose(sub["duration_sec"], 1.0, atol=1e-3)]
    cand = full_1s.iloc[0] if not full_1s.empty else sub.iloc[0]
    wav = (
        load_wav_int16_fixed(gsc_dir / cand["rel_path"]).astype(np.float32)
        / 32768.0
    )
    return wav, str(cand["rel_path"])


def main() -> None:
    """Compute dataset EDA statistics and export PNG/SVG diagnostic figures."""
    args = parse_args()
    console = Console()
    data_root = args.data_root
    manifests_dir = data_root / "manifests"
    gsc_dir = data_root / "raw" / "speech_commands_v0.02"

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    with (manifests_dir / "noise_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        noise_manifest = json.load(fh)
    probe_df = pd.read_csv(manifests_dir / "speaker_probe_split.csv")

    split_audit = assert_speaker_disjoint(manifest_df)
    rms_df = _compute_rms_stats(manifest_df, data_root=data_root)
    noise_bank = load_noise_bank(noise_manifest, data_root=data_root)

    # Export all 6 EDA figures
    out_dir = args.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1 = plot_class_distribution(manifest_df)
    save_figure(fig1, out_dir / "01_class_distribution")

    fig2 = plot_speaker_distribution(manifest_df, min_probe_clips=4)
    save_figure(fig2, out_dir / "02_speaker_distribution")

    fig3 = plot_audio_quality_audit(manifest_df, rms_df)
    save_figure(fig3, out_dir / "03_audio_quality_audit")

    wav_tree, rel_tree = _pick_representative_clip(
        manifest_df, gsc_dir, "tree", split="test"
    )
    wav_three, rel_three = _pick_representative_clip(
        manifest_df, gsc_dir, "three", split="test"
    )
    fig4 = plot_minimal_pair_comparison(
        wav_tree, wav_three, "tree", "three", sr=SAMPLE_RATE
    )
    save_figure(fig4, out_dir / "04_minimal_pair_tree_vs_three")

    noise_key = (
        "demand_straffic" if "demand_straffic" in noise_bank else "running_tap"
    )
    noise_slice = extract_noise_slice(noise_bank[noise_key], start_sample=0)
    fig5 = plot_snr_corruption_grid(
        wav_three, noise_slice, "three", noise_key, sr=SAMPLE_RATE
    )
    save_figure(fig5, out_dir / "05_snr_corruption_grid")

    fig6 = plot_noise_spectra(noise_bank, noise_manifest, sr=SAMPLE_RATE)
    save_figure(fig6, out_dir / "06_noise_spectra")

    shorter_pct = 100.0 * float(np.mean(manifest_df["duration_sec"] < 0.999))
    eda_summary = {
        "split_audit": split_audit,
        "shorter_than_1s_pct": shorter_pct,
        "rms_dbfs_median": float(rms_df["rms_dbfs"].median()),
        "rms_dbfs_p10": float(rms_df["rms_dbfs"].quantile(0.10)),
        "rms_dbfs_p90": float(rms_df["rms_dbfs"].quantile(0.90)),
        "near_clipping_pct": float(
            100.0 * np.mean(rms_df["peak_abs"] >= 0.999)
        ),
        "representative_clips": {
            "tree": rel_tree,
            "three": rel_three,
            "noise": noise_key,
        },
        "speaker_probe_test_cohort": {
            "eligible_speakers": int(probe_df["speaker_id"].nunique()),
            "total_clips": int(len(probe_df)),
            "probe_train": int(
                (probe_df["probe_split"] == "probe_train").sum()
            ),
            "probe_test": int((probe_df["probe_split"] == "probe_test").sum()),
        },
        "figures_dir": out_dir.as_posix(),
    }
    with (manifests_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(eda_summary, fh, indent=2)

    console.print(
        f"[bold green]Exported 6 EDA figures (.png + .svg) "
        f"to {out_dir}[/bold green]"
    )
    n_probe_spk = eda_summary["speaker_probe_test_cohort"]["eligible_speakers"]
    console.print(
        f"Clips < 1.0s: {shorter_pct:.2f}% | "
        f"Median RMS: {eda_summary['rms_dbfs_median']:.1f} dBFS | "
        f"Speaker probe cohort: {n_probe_spk} speakers"
    )


if __name__ == "__main__":
    main()
