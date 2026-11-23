"""Unified SNR-grid evaluation, latency benchmark, and resource telemetry."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_conformer import ConformerKWSAdapter  # noqa: E402

from speech_kws.data.constants import (  # noqa: E402
    CLASSES_12,
    CLASSES_35,
    CLIP_SAMPLES,
)
from speech_kws.data.datasets import INT16_SCALE  # noqa: E402
from speech_kws.data.noise import load_noise_bank  # noqa: E402
from speech_kws.data.ram_cache import build_or_load_split_cache  # noqa: E402
from speech_kws.eval.metrics import benchmark_latency  # noqa: E402
from speech_kws.eval.runner import (  # noqa: E402
    KWSModelAdapter,
    evaluate_snr_grid,
)
from speech_kws.models.gmm_hmm import GMMHMMCWS  # noqa: E402
from speech_kws.utils.config import load_config  # noqa: E402
from speech_kws.utils.repro import get_device  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for unified SNR evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-type",
        choices=["gmm_hmm", "conformer"],
        required=True,
        help="Model architecture to load and evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to gmm_hmm.pkl or Conformer best.pt/last.pt checkpoint.",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=None,
        help="Optional training YAML config override/fallback.",
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=Path("configs/eval_snr.yaml"),
        help="Path to SNR evaluation YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write preds_*.npz, eval_summary, resource_metrics.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override ('cpu', 'mps', 'auto').",
    )
    parser.add_argument(
        "--override",
        action="extend",
        nargs="+",
        default=[],
        help="Dotted config overrides (e.g. eval.batch_size=64).",
    )
    return parser.parse_args(argv)


class _ConditionTimingAdapter:
    """Proxy adapter recording pure per-condition inference wall time."""

    def __init__(
        self,
        adapter: KWSModelAdapter,
        num_samples: int,
        sync_mps: bool,
    ) -> None:
        self._adapter = adapter
        self._num_samples = int(num_samples)
        self._sync_mps = bool(
            sync_mps
            and torch.backends.mps.is_available()
            and hasattr(torch, "mps")
        )
        self.name = adapter.name
        self.protocol = adapter.protocol
        self._seen_in_cond = 0
        self._cond_start: float | None = None
        self.condition_timings_sec: list[float] = []

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        """Forward predict_logits while timing each full condition sweep."""
        if self._seen_in_cond == 0:
            if self._sync_mps:
                torch.mps.synchronize()
            self._cond_start = time.perf_counter()

        logits = self._adapter.predict_logits(waveforms)
        self._seen_in_cond += len(waveforms)

        if self._seen_in_cond >= self._num_samples:
            if self._sync_mps:
                torch.mps.synchronize()
            assert self._cond_start is not None
            self.condition_timings_sec.append(
                time.perf_counter() - self._cond_start
            )
            self._seen_in_cond = 0
            self._cond_start = None
        return logits


def _rss_mib(who: int) -> float:
    """Return peak RSS in MiB (macOS reports bytes; Linux reports KiB)."""
    raw = float(resource.getrusage(who).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return raw / divisor


def _mps_memory_mib(device_str: str) -> dict[str, float] | None:
    """Return MPS memory stats in MiB if running on MPS, else None."""
    if (
        device_str != "mps"
        or not torch.backends.mps.is_available()
        or not hasattr(torch, "mps")
    ):
        return None
    torch.mps.synchronize()
    scale = 1024.0 * 1024.0
    return {
        "current_allocated_mib": float(
            torch.mps.current_allocated_memory() / scale
        ),
        "driver_allocated_mib": float(
            torch.mps.driver_allocated_memory() / scale
        ),
        "recommended_max_mib": float(
            torch.mps.recommended_max_memory() / scale
        ),
    }


def _resolve_git_info_sandbox_safe(repo_dir: Path) -> dict[str, Any]:
    """Probe system and CLT git binaries so SHA resolves inside sandbox."""
    for git_bin in (
        "git",
        "/Library/Developer/CommandLineTools/usr/bin/git",
        "/opt/homebrew/bin/git",
        "/usr/local/bin/git",
    ):
        try:
            sha = subprocess.check_output(
                [git_bin, "rev-parse", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            status = subprocess.check_output(
                [git_bin, "status", "--porcelain"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            return {"git_sha": sha, "git_dirty": bool(status)}
        except Exception:
            continue
    return {"git_sha": None, "git_dirty": None}


def _make_fixed_batch(
    clean_waveforms: np.ndarray, batch_size: int
) -> np.ndarray:
    """Return contiguous (batch_size, CLIP_SAMPLES) float32 waveforms."""
    if len(clean_waveforms) == 0:
        raise ValueError("Cannot build latency batch from empty waveforms.")
    if len(clean_waveforms) >= batch_size:
        return np.ascontiguousarray(
            clean_waveforms[:batch_size], dtype=np.float32
        )
    reps = (batch_size + len(clean_waveforms) - 1) // len(clean_waveforms)
    tiled = np.tile(clean_waveforms, (reps, 1))[:batch_size]
    return np.ascontiguousarray(
        tiled.reshape(batch_size, CLIP_SAMPLES), dtype=np.float32
    )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run Clean + SNR-grid evaluation, latency benchmarks, and logging."""
    args = parse_args(argv)
    eval_cfg = load_config(args.eval_config, overrides=args.override)
    train_cfg = (
        load_config(args.train_config, overrides=args.override)
        if args.train_config is not None
        else None
    )

    eval_section = eval_cfg["eval"]
    protocol = str(eval_section["protocol"])
    if protocol not in ("35class", "12class"):
        raise ValueError(
            f"Unsupported eval protocol {protocol!r}; "
            "expected '35class' or '12class'."
        )
    class_names = CLASSES_35 if protocol == "35class" else CLASSES_12
    label_col = "label_35" if protocol == "35class" else "label_12"

    paths_cfg = eval_cfg["paths"]
    manifests_dir = Path(paths_cfg["manifests_dir"])
    gsc_dir = Path(paths_cfg["gsc_dir"])
    cache_dir = Path(paths_cfg["cache_dir"])
    data_root = Path(paths_cfg["data_root"])

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    test_int16 = build_or_load_split_cache(
        manifest_df, split="test", gsc_dir=gsc_dir, cache_dir=cache_dir
    )
    clean_waveforms = (
        np.ascontiguousarray(test_int16, dtype=np.float32) * INT16_SCALE
    )
    labels = test_df[label_col].to_numpy(dtype=np.int64)

    noise_schedule_df = pd.read_csv(manifests_dir / "eval_noise_schedule.csv")
    domains = [str(d) for d in eval_section.get("domains", ["indomain", "ood"])]
    noise_schedule_df = noise_schedule_df[
        noise_schedule_df["domain"].isin(domains)
    ].copy()

    with (manifests_dir / "noise_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        noise_manifest = json.load(fh)
    noise_bank = load_noise_bank(noise_manifest, data_root=data_root)

    if args.model_type == "gmm_hmm":
        device_str = "cpu"
        num_workers_override: int | None = None
        if train_cfg is not None:
            hmm_sec = train_cfg.get("model", {}).get("hmm", {})
            if "num_workers" in hmm_sec:
                num_workers_override = int(hmm_sec["num_workers"])
        adapter: KWSModelAdapter = GMMHMMCWS.load(
            args.checkpoint,
            protocol=protocol,
            num_workers=num_workers_override,
        )
    else:
        pref = args.device or str(eval_cfg["experiment"].get("device", "auto"))
        device = get_device(pref)
        device_str = device.type
        conformer_adapter = ConformerKWSAdapter.from_checkpoint(
            args.checkpoint, config=train_cfg, device=device
        )
        if conformer_adapter.protocol != protocol:
            raise ValueError(
                f"Checkpoint protocol {conformer_adapter.protocol!r} != "
                f"eval protocol {protocol!r}."
            )
        adapter = conformer_adapter

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mps_pre_eval = _mps_memory_mib(device_str)

    timed_adapter = _ConditionTimingAdapter(
        adapter=adapter,
        num_samples=len(clean_waveforms),
        sync_mps=(device_str == "mps"),
    )
    t_grid0 = time.perf_counter()
    results = evaluate_snr_grid(
        adapter=timed_adapter,
        clean_waveforms=clean_waveforms,
        labels=labels,
        class_names=class_names,
        noise_schedule_df=noise_schedule_df,
        noise_bank=noise_bank,
        snr_levels=eval_section["snr_levels_db"],
        batch_size=int(eval_section["batch_size"]),
        output_dir=args.output_dir,
    )
    total_eval_wall_sec = float(time.perf_counter() - t_grid0)
    mps_post_eval = _mps_memory_mib(device_str)

    warmup = int(eval_section.get("latency_warmup", 5))
    trials = int(eval_section.get("latency_trials", 50))
    sync_mps = device_str == "mps"

    x_b1 = _make_fixed_batch(clean_waveforms, 1)
    lat_b1: dict[str, Any] = dict(
        benchmark_latency(
            lambda: adapter.predict_logits(x_b1),
            warmup=warmup,
            trials=trials,
            sync_mps=sync_mps,
        )
    )
    lat_b1["batch_size"] = 1
    lat_b1["throughput_clips_per_sec"] = float(
        1.0 / max(1e-9, float(lat_b1["median_ms"]) / 1000.0)
    )

    x_b256 = _make_fixed_batch(clean_waveforms, 256)
    lat_b256: dict[str, Any] = dict(
        benchmark_latency(
            lambda: adapter.predict_logits(x_b256),
            warmup=warmup,
            trials=trials,
            sync_mps=sync_mps,
        )
    )
    lat_b256["batch_size"] = 256
    lat_b256["throughput_clips_per_sec"] = float(
        256.0 / max(1e-9, float(lat_b256["median_ms"]) / 1000.0)
    )

    mps_post_latency = _mps_memory_mib(device_str)

    if hasattr(adapter, "close"):
        adapter.close()  # type: ignore[attr-defined]

    self_max_rss_mib = _rss_mib(resource.RUSAGE_SELF)
    children_max_rss_mib = _rss_mib(resource.RUSAGE_CHILDREN)

    if len(timed_adapter.condition_timings_sec) != len(results["conditions"]):
        raise RuntimeError(
            "Condition timing count mismatch: "
            f"{len(timed_adapter.condition_timings_sec)} != "
            f"{len(results['conditions'])}."
        )

    condition_resources: list[dict[str, Any]] = []
    for cond_entry, inf_sec in zip(
        results["conditions"],
        timed_adapter.condition_timings_sec,
        strict=True,
    ):
        clips_per_sec = float(len(clean_waveforms) / max(1e-9, inf_sec))
        cond_entry["inference_sec"] = float(inf_sec)
        cond_entry["clips_per_sec"] = clips_per_sec
        condition_resources.append(
            {
                "condition": cond_entry["condition"],
                "domain": cond_entry["domain"],
                "snr_db": cond_entry["snr_db"],
                "accuracy": cond_entry["accuracy"],
                "inference_sec": float(inf_sec),
                "clips_per_sec": clips_per_sec,
            }
        )

    total_inference_sec = float(sum(timed_adapter.condition_timings_sec))
    total_clips_evaluated = len(results["conditions"]) * len(clean_waveforms)
    overall_clips_per_sec = float(
        total_clips_evaluated / max(1e-9, total_eval_wall_sec)
    )

    memory_block: dict[str, Any] = {
        "self_max_rss_mib": self_max_rss_mib,
        "children_max_rss_mib": children_max_rss_mib,
        "mps_pre_eval": mps_pre_eval,
        "mps_post_eval": mps_post_eval,
        "mps_post_latency": mps_post_latency,
    }

    results["model_type"] = args.model_type
    results["checkpoint"] = str(args.checkpoint)
    results["device"] = device_str
    results["total_eval_wall_sec"] = total_eval_wall_sec
    results["total_inference_sec"] = total_inference_sec
    results["overall_clips_per_sec"] = overall_clips_per_sec
    results["latency_b1"] = lat_b1
    results["latency_b256"] = lat_b256
    results["memory"] = memory_block

    with (args.output_dir / "eval_summary.json").open(
        "w", encoding="utf-8"
    ) as fh:
        json.dump(results, fh, indent=2)

    git_info = _resolve_git_info_sandbox_safe(REPO_ROOT)
    resource_metrics: dict[str, Any] = {
        "model_type": args.model_type,
        "model_name": adapter.name,
        "protocol": protocol,
        "checkpoint": str(args.checkpoint),
        "device": device_str,
        "num_test_clips": int(len(clean_waveforms)),
        "num_conditions": int(len(results["conditions"])),
        "total_eval_wall_sec": total_eval_wall_sec,
        "total_inference_sec": total_inference_sec,
        "overall_clips_per_sec": overall_clips_per_sec,
        "latency_b1": lat_b1,
        "latency_b256": lat_b256,
        "memory": memory_block,
        "conditions": condition_resources,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        **git_info,
    }
    with (args.output_dir / "resource_metrics.json").open(
        "w", encoding="utf-8"
    ) as fh:
        json.dump(resource_metrics, fh, indent=2)

    console = Console()
    table = Table(
        title=f"SNR Evaluation Summary ({adapter.name}, {device_str})"
    )
    table.add_column("Condition", style="bold")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("Throughput (clips/s)", justify="right")
    for cond in results["conditions"]:
        table.add_row(
            str(cond["condition"]),
            f"{cond['accuracy'] * 100.0:.2f}%",
            f"{cond['macro_f1']:.4f}",
            f"{cond['clips_per_sec']:.1f}",
        )
    console.print(table)
    console.print(
        f"[bold]Latency B=1:[/bold] {lat_b1['median_ms']:.2f} ms | "
        f"[bold]B=256:[/bold] {lat_b256['median_ms']:.2f} ms | "
        f"[bold]Self RSS:[/bold] {self_max_rss_mib:.1f} MiB"
    )

    return results


if __name__ == "__main__":
    main()
