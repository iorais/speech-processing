"""Train the left-to-right Bakis MFCC + GMM-HMM baseline on CPU."""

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
from rich.console import Console
from rich.table import Table

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES
from speech_kws.data.datasets import INT16_SCALE
from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.noise import extract_noise_slice, load_noise_bank
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.eval.metrics import compute_classification_metrics
from speech_kws.models.gmm_hmm import GMMHMMCWS
from speech_kws.utils.config import load_config
from speech_kws.utils.repro import (
    create_run_dir,
    seed_everything,
    snapshot_run_metadata,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for GMM-HMM training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gmm_hmm.yaml"),
        help="Path to YAML training config.",
    )
    parser.add_argument(
        "--override",
        action="extend",
        nargs="+",
        default=[],
        help="Dotted config overrides (e.g. model.hmm.n_iter=5).",
    )
    parser.add_argument(
        "--protocol",
        choices=["35class", "12class"],
        default=None,
        help="Override evaluation protocol stored with the model.",
    )
    parser.add_argument(
        "--silence-clips",
        type=int,
        default=2400,
        help="Number of training silence slices from train noise partition.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional explicit run output directory.",
    )
    parser.add_argument(
        "--skip-val-eval",
        action="store_true",
        default=False,
        help="Skip validation split evaluation after training.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=256,
        help="Batch size for validation split evaluation.",
    )
    return parser.parse_args(argv)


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


def _patch_env_snapshot_git(run_dir: Path, repo_dir: Path) -> dict[str, Any]:
    """Ensure env_snapshot.json contains git metadata when resolvable."""
    snap_path = run_dir / "env_snapshot.json"
    with snap_path.open("r", encoding="utf-8") as fh:
        snap = json.load(fh)
    if snap.get("git_sha") is None:
        resolved = _resolve_git_info_sandbox_safe(repo_dir)
        if resolved.get("git_sha") is not None:
            snap.update(resolved)
            with snap_path.open("w", encoding="utf-8") as fh:
                json.dump(snap, fh, indent=2)
    return snap


def _rss_mib(who: int) -> float:
    """Return peak RSS in MiB (macOS reports bytes; Linux reports KiB)."""
    raw = float(resource.getrusage(who).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return raw / divisor


def _build_train_silence_clips(
    noise_manifest: dict[str, Any],
    noise_bank: dict[str, np.ndarray],
    n_clips: int,
    seed: int,
) -> np.ndarray | None:
    """Extract training-only silence clips from partition=='train' noise."""
    if n_clips <= 0:
        return None
    train_ids = [
        str(e["noise_id"])
        for e in noise_manifest["entries"]
        if e.get("partition") == "train"
    ]
    if not train_ids:
        raise ValueError(
            "No partition=='train' entries found in noise_manifest.json."
        )
    rng = np.random.default_rng(seed + 101)
    clips = np.empty((n_clips, CLIP_SAMPLES), dtype=np.float32)
    for idx in range(n_clips):
        nid = train_ids[int(rng.integers(0, len(train_ids)))]
        noise_arr = noise_bank[nid]
        max_start = max(1, len(noise_arr) - CLIP_SAMPLES)
        start = int(rng.integers(0, max_start))
        gain = float(rng.uniform(0.005, 0.1))
        clips[idx] = extract_noise_slice(
            noise_arr, start, CLIP_SAMPLES
        ) * np.float32(gain)
    return clips


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run GMM-HMM training, validation evaluation, and resource logging."""
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.override)
    resolved_protocol = args.protocol or str(cfg["training"]["protocol"])
    if resolved_protocol == "12class" and int(args.silence_clips) <= 0:
        raise ValueError(
            "12class protocol requires --silence-clips > 0, "
            f"got {args.silence_clips}."
        )
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)

    if args.run_dir is not None:
        run_dir = args.run_dir
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(
            cfg["paths"]["runs_root"], cfg["experiment"]["name"], seed
        )

    snapshot_run_metadata(run_dir, cfg, repo_dir=REPO_ROOT)
    env_snap = _patch_env_snapshot_git(run_dir, REPO_ROOT)

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    gsc_dir = Path(cfg["paths"]["gsc_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])
    data_root = Path(cfg["paths"]["data_root"])

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    assert_speaker_disjoint(manifest_df)

    with (manifests_dir / "noise_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        noise_manifest = json.load(fh)
    noise_bank = load_noise_bank(noise_manifest, data_root=data_root)

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(
        drop=True
    )
    train_int16 = build_or_load_split_cache(
        manifest_df, split="train", gsc_dir=gsc_dir, cache_dir=cache_dir
    )
    train_f32 = (
        np.ascontiguousarray(train_int16, dtype=np.float32) * INT16_SCALE
    )

    word_waveforms: dict[str, np.ndarray] = {}
    for word in CLASSES_35:
        mask = (train_df["word"] == word).to_numpy()
        word_waveforms[word] = np.ascontiguousarray(train_f32[mask])

    silence_waveforms = _build_train_silence_clips(
        noise_manifest=noise_manifest,
        noise_bank=noise_bank,
        n_clips=int(args.silence_clips),
        seed=seed,
    )

    model = GMMHMMCWS.from_config(cfg, protocol=args.protocol)
    model.fit(word_waveforms, silence_waveforms=silence_waveforms)

    ckpt_path = run_dir / "checkpoints" / "gmm_hmm.pkl"
    model.save(ckpt_path)
    ckpt_size_bytes = int(ckpt_path.stat().st_size)

    mfcc_sec = float(model.train_stats_["mfcc_sec"])
    fit_sec = float(model.train_stats_["fit_sec"])
    total_train_sec = float(model.train_stats_["total_train_sec"])
    n_train_clips = int(len(train_f32))
    n_silence_clips = (
        int(len(silence_waveforms)) if silence_waveforms is not None else 0
    )
    n_total_fit_clips = n_train_clips + n_silence_clips
    train_clips_per_sec = float(n_total_fit_clips / max(1e-9, total_train_sec))

    val_accuracy: float | None = None
    val_macro_f1: float | None = None
    val_eval_sec: float | None = None
    val_clips_per_sec: float | None = None

    if not args.skip_val_eval:
        val_df = manifest_df[manifest_df["split"] == "val"].reset_index(
            drop=True
        )
        val_int16 = build_or_load_split_cache(
            manifest_df, split="val", gsc_dir=gsc_dir, cache_dir=cache_dir
        )
        val_f32 = (
            np.ascontiguousarray(val_int16, dtype=np.float32) * INT16_SCALE
        )
        label_col = "label_35" if model.protocol == "35class" else "label_12"
        y_true = val_df[label_col].to_numpy(dtype=np.int64)

        t_val0 = time.perf_counter()
        logit_chunks: list[np.ndarray] = []
        bs = max(1, int(args.eval_batch_size))
        for start in range(0, len(val_f32), bs):
            batch = np.ascontiguousarray(val_f32[start : start + bs])
            logit_chunks.append(model.predict_logits(batch))
        logits = (
            np.concatenate(logit_chunks, axis=0)
            if logit_chunks
            else np.empty((0, model.num_classes), dtype=np.float32)
        )
        y_pred = np.argmax(logits, axis=1).astype(np.int64)
        val_eval_sec = float(time.perf_counter() - t_val0)
        val_clips_per_sec = float(len(val_f32) / max(1e-9, val_eval_sec))

        val_metrics = compute_classification_metrics(
            y_true, y_pred, class_names=model.class_names
        )
        val_accuracy = float(val_metrics["accuracy"])
        val_macro_f1 = float(val_metrics["macro_f1"])
        with (run_dir / "eval" / "val_metrics.json").open(
            "w", encoding="utf-8"
        ) as fh:
            json.dump(val_metrics, fh, indent=2)

    # Terminate worker pools before reading RUSAGE_CHILDREN peak RSS.
    model.close()
    rss_self_mib = _rss_mib(resource.RUSAGE_SELF)
    rss_children_max_mib = _rss_mib(resource.RUSAGE_CHILDREN)

    summary: dict[str, Any] = {
        "experiment": cfg["experiment"]["name"],
        "model_type": "gmm_hmm",
        "protocol": model.protocol,
        "seed": seed,
        "git_sha": env_snap.get("git_sha"),
        "word_classes": len(CLASSES_35),
        "has_silence_hmm": model.silence_hmm_ is not None,
        "hyperparameters": {
            "word_states": model.word_states,
            "silence_states": model.silence_states,
            "n_mix": model.n_mix,
            "covariance_type": model.covariance_type,
            "min_covar": model.min_covar,
            "n_iter": model.n_iter,
            "num_workers": model.num_workers,
            "features": model.feature_cfg,
        },
        "n_train_clips": n_train_clips,
        "n_silence_clips": n_silence_clips,
        "mfcc_sec": mfcc_sec,
        "fit_sec": fit_sec,
        "total_train_sec": total_train_sec,
        "train_clips_per_sec": train_clips_per_sec,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_macro_f1,
        "val_eval_sec": val_eval_sec,
        "val_clips_per_sec": val_clips_per_sec,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_bytes": ckpt_size_bytes,
        "run_dir": str(run_dir),
    }
    with (run_dir / "train_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    resource_metrics: dict[str, Any] = {
        "device": "cpu",
        "num_workers": model.num_workers,
        "rss_self_mib": rss_self_mib,
        "rss_children_max_mib": rss_children_max_mib,
        "rss_note": (
            "RUSAGE_CHILDREN.ru_maxrss reports the peak RSS of the largest "
            "single terminated worker process."
        ),
        "mfcc_sec": mfcc_sec,
        "fit_sec": fit_sec,
        "total_train_sec": total_train_sec,
        "train_clips_per_sec": train_clips_per_sec,
        "val_eval_sec": val_eval_sec,
        "val_clips_per_sec": val_clips_per_sec,
        "checkpoint_size_bytes": ckpt_size_bytes,
    }
    with (run_dir / "resource_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(resource_metrics, fh, indent=2)

    console = Console()
    table = Table(title="GMM-HMM Training Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Run Dir", str(run_dir))
    table.add_row("MFCC Extraction (s)", f"{mfcc_sec:.2f}")
    table.add_row("EM Fit (s)", f"{fit_sec:.2f}")
    table.add_row("Train Throughput (clips/s)", f"{train_clips_per_sec:.1f}")
    if val_accuracy is not None:
        table.add_row("Val Accuracy", f"{val_accuracy * 100.0:.2f}%")
        table.add_row("Val Macro-F1", f"{val_macro_f1:.4f}")
    table.add_row("Host Self RSS (MiB)", f"{rss_self_mib:.1f}")
    table.add_row("Worker Max RSS (MiB)", f"{rss_children_max_mib:.1f}")
    console.print(table)

    return summary


if __name__ == "__main__":
    main()
