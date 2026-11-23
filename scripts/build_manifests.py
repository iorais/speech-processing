"""Build speaker-disjoint manifests, noise schedules, and int16 RAM caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from speech_kws.data.manifests import save_all_manifests
from speech_kws.data.ram_cache import build_or_load_split_cache


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for manifest and RAM-cache generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--build-cache",
        action="store_true",
        help="Build int16 RAM .npy caches.",
    )
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Rebuild RAM caches from WAVs.",
    )
    parser.add_argument("--seed", type=int, default=20261122)
    return parser.parse_args()


def main() -> None:
    """Build speaker-disjoint manifests and optional int16 RAM caches."""
    args = parse_args()
    console = Console()

    data_root = args.data_root
    gsc_dir = data_root / "raw" / "speech_commands_v0.02"
    demand_dir = data_root / "raw" / "demand"
    manifests_dir = data_root / "manifests"
    cache_dir = data_root / "cache"

    summary = save_all_manifests(
        gsc_dir=gsc_dir,
        demand_dir=demand_dir if demand_dir.exists() else None,
        manifests_dir=manifests_dir,
        data_root=data_root,
        seed=args.seed,
    )

    audit = summary["split_audit"]
    table = Table(title="GSC v2 Speaker-Disjoint Manifest Audit")
    table.add_column("Split", style="bold")
    table.add_column("Clips", justify="right")
    table.add_column("Unique Speakers", justify="right")
    for split in ("train", "val", "test"):
        table.add_row(
            split,
            f"{audit['split_clips'][split]:,}",
            f"{audit['split_speakers'][split]:,}",
        )
    table.add_row(
        "TOTAL",
        f"{audit['total_clips']:,}",
        f"{audit['total_speakers']:,}",
        style="bold green",
    )
    console.print(table)
    console.print(
        f"[green]Speaker overlap check passed:[/green] {audit['overlaps']} | "
        f"Noise files: {summary['noise_entries']} | "
        f"Silence slices: {summary['test_silence_slices']} | "
        f"Speaker probe clips: {summary['speaker_probe_clips']} "
        f"({summary['speaker_probe_speakers']} speakers)"
    )

    with (manifests_dir / "manifest_summary.json").open(
        "w", encoding="utf-8"
    ) as fh:
        json.dump(summary, fh, indent=2)

    if args.build_cache:
        manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
        total_bytes = 0
        for split in ("train", "val", "test"):
            arr = build_or_load_split_cache(
                manifest_df=manifest_df,
                split=split,
                gsc_dir=gsc_dir,
                cache_dir=cache_dir,
                force=args.force_cache,
            )
            total_bytes += int(arr.nbytes)
            console.print(
                f"[cyan]Cached {split}:[/cyan] shape={arr.shape}, "
                f"dtype={arr.dtype}, size={arr.nbytes / (1024**3):.2f} GiB"
            )
        console.print(
            f"[bold green]Total int16 RAM cache size:[/bold green] "
            f"{total_bytes / (1024**3):.2f} GiB"
        )


if __name__ == "__main__":
    main()
