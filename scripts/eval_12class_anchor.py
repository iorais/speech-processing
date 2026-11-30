"""Evaluate 12-class KWS models on the canonical GSC v2 clean anchor benchmark.

Evaluates both:
1. ``warden_balanced`` (~4,890 clips: all core-10 test clips + 408 stratified
   unknown clips + 408 deterministic held-out silence slices from
   ``test_silence_slices.csv``), matching standard GSC v2 12-class literature.
2. ``full_test_plus_silence`` (all 11,005 test clips + 408 silence slices).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_conformer import ConformerKWSAdapter  # noqa: E402

from speech_kws.data.constants import (  # noqa: E402
    CLASSES_12,
    CLIP_SAMPLES,
)
from speech_kws.data.datasets import INT16_SCALE  # noqa: E402
from speech_kws.data.noise import (  # noqa: E402
    extract_noise_slice,
    load_noise_bank,
)
from speech_kws.data.ram_cache import build_or_load_split_cache  # noqa: E402
from speech_kws.eval.metrics import compute_classification_metrics  # noqa: E402
from speech_kws.eval.runner import KWSModelAdapter  # noqa: E402
from speech_kws.models.gmm_hmm import GMMHMMCWS  # noqa: E402
from speech_kws.utils.repro import get_device  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for 12-class clean anchor evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-type",
        choices=("gmm_hmm", "conformer"),
        required=True,
        help="Architecture to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to gmm_hmm.pkl or 12-class Conformer best.pt checkpoint.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for Conformer evaluation ('auto', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for selecting 408 stratified unknown clips.",
    )
    return parser.parse_args(argv)


def build_silence_test_waveforms(
    silence_df: pd.DataFrame,
    noise_bank: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize deterministic silence test waveforms from manifest slices."""
    n = len(silence_df)
    wavs = np.empty((n, CLIP_SAMPLES), dtype=np.float32)
    labels = np.full(n, CLASSES_12.index("silence"), dtype=np.int64)
    for idx, row in silence_df.reset_index(drop=True).iterrows():
        noise_arr = noise_bank[str(row["noise_id"])]
        slc = extract_noise_slice(
            noise_arr, int(row["start_sample"]), CLIP_SAMPLES
        )
        wavs[idx] = slc * np.float32(row["gain"])
    return wavs, labels


def select_warden_balanced_indices(
    labels_12: np.ndarray,
    n_unknown_target: int = 408,
    seed: int = 42,
) -> np.ndarray:
    """Return sorted indices for all core-10 clips plus ``n_unknown_target``."""
    unk_idx = CLASSES_12.index("unknown")
    core = np.flatnonzero(labels_12 < unk_idx)
    unk = np.flatnonzero(labels_12 == unk_idx)
    rng = np.random.default_rng(seed)
    take = min(len(unk), int(n_unknown_target))
    chosen_unk = rng.choice(unk, size=take, replace=False)
    combined = np.concatenate([core, chosen_unk])
    combined.sort()
    return combined.astype(np.int64)


def _predict_batched(
    adapter: KWSModelAdapter,
    waveforms: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference and return integer class predictions."""
    preds: list[np.ndarray] = []
    for start in range(0, len(waveforms), batch_size):
        logits = adapter.predict_logits(waveforms[start : start + batch_size])
        preds.append(np.argmax(logits, axis=1).astype(np.int64))
    return np.concatenate(preds, axis=0)


def _score_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    metrics = compute_classification_metrics(
        y_true=y_true, y_pred=y_pred, class_names=CLASSES_12
    )
    per_class = metrics["per_class_accuracy"]
    return {
        "n_clips": int(len(y_true)),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "unknown_recall": float(per_class.get("unknown") or 0.0),
        "silence_recall": float(per_class.get("silence") or 0.0),
        "per_class_accuracy": per_class,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run canonical 12-class clean anchor evaluation and save JSON."""
    args = parse_args(argv)
    t0 = time.perf_counter()

    manifests_dir = args.data_root / "manifests"
    gsc_dir = args.data_root / "raw" / "speech_commands_v0.02"
    cache_dir = args.data_root / "cache"

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    test_int16 = build_or_load_split_cache(
        manifest_df, split="test", gsc_dir=gsc_dir, cache_dir=cache_dir
    )
    speech_wavs = (
        np.ascontiguousarray(test_int16, dtype=np.float32) * INT16_SCALE
    )
    speech_labels = test_df["label_12"].to_numpy(dtype=np.int64)

    silence_df = pd.read_csv(manifests_dir / "test_silence_slices.csv")
    with (manifests_dir / "noise_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        noise_manifest = json.load(fh)
    noise_bank = load_noise_bank(noise_manifest, data_root=args.data_root)
    sil_wavs, sil_labels = build_silence_test_waveforms(silence_df, noise_bank)

    if args.model_type == "gmm_hmm":
        device_str = "cpu"
        adapter: KWSModelAdapter = GMMHMMCWS.load(
            args.checkpoint, protocol="12class"
        )
    else:
        device = get_device(args.device)
        device_str = device.type
        adapter = ConformerKWSAdapter.from_checkpoint(
            args.checkpoint, device=device
        )
        if adapter.protocol != "12class":
            raise ValueError(
                f"Expected 12class checkpoint, got {adapter.protocol!r}."
            )

    all_wavs = np.concatenate([speech_wavs, sil_wavs], axis=0)
    all_labels = np.concatenate([speech_labels, sil_labels], axis=0)
    all_preds = _predict_batched(adapter, all_wavs, batch_size=args.batch_size)

    n_speech = len(speech_labels)
    bal_speech_idx = select_warden_balanced_indices(
        speech_labels, n_unknown_target=len(sil_labels), seed=int(args.seed)
    )
    sil_idx = np.arange(n_speech, len(all_labels), dtype=np.int64)
    bal_idx = np.concatenate([bal_speech_idx, sil_idx])

    summary: dict[str, Any] = {
        "model_name": adapter.name,
        "model_type": args.model_type,
        "checkpoint": str(args.checkpoint),
        "protocol": "12class",
        "device": device_str,
        "seed": int(args.seed),
        "wall_sec": float(time.perf_counter() - t0),
        "warden_balanced": _score_subset(
            all_labels[bal_idx], all_preds[bal_idx]
        ),
        "full_test_plus_silence": _score_subset(all_labels, all_preds),
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    console = Console()
    table = Table(title=f"12-Class Clean Anchor ({adapter.name}, {device_str})")
    table.add_column("Benchmark", style="bold")
    table.add_column("Clips", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("Unknown Rec", justify="right")
    table.add_column("Silence Rec", justify="right")
    for key in ("warden_balanced", "full_test_plus_silence"):
        s = summary[key]
        table.add_row(
            key,
            str(s["n_clips"]),
            f"{s['accuracy'] * 100:.2f}%",
            f"{s['macro_f1']:.4f}",
            f"{s['unknown_recall'] * 100:.2f}%",
            f"{s['silence_recall'] * 100:.2f}%",
        )
    console.print(table)
    return summary


if __name__ == "__main__":
    main()
