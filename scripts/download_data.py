"""CLI to download GSC v0.02 and DEMAND 16 kHz noise packs."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from speech_kws.data.download import download_demand, download_gsc_v2


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset downloading."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--skip-demand", action="store_true", help="Skip DEMAND noise download."
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-download and extraction."
    )
    parser.add_argument(
        "--remove-archives",
        action="store_true",
        help="Delete .tar.gz / .zip archives after successful extraction.",
    )
    return parser.parse_args()


def main() -> None:
    """Download GSC v0.02 and DEMAND 16 kHz noise packs."""
    args = parse_args()
    console = Console()
    keep_archive = not args.remove_archives

    console.print(
        f"[bold blue]Downloading GSC v0.02 into {args.data_root}...[/bold blue]"
    )
    gsc_dir = download_gsc_v2(
        args.data_root, keep_archive=keep_archive, force=args.force
    )
    console.print(f"[green]GSC v0.02 ready:[/green] {gsc_dir}")

    if not args.skip_demand:
        console.print(
            "[bold blue]Downloading DEMAND 16 kHz packs "
            "(STRAFFIC, PCAFETER)...[/bold blue]"
        )
        demand_dirs = download_demand(
            args.data_root,
            packs=("straffic", "pcafeter"),
            keep_archive=keep_archive,
            force=args.force,
        )
        for pack, path in demand_dirs.items():
            console.print(f"[green]DEMAND {pack} ready:[/green] {path}")


if __name__ == "__main__":
    main()
