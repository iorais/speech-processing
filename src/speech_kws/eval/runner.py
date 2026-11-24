"""Unified SNR evaluation runner across all four KWS model architectures."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from speech_kws.data.constants import CLIP_SAMPLES
from speech_kws.data.noise import extract_noise_slice, mix_at_snr
from speech_kws.eval.metrics import compute_classification_metrics


class KWSModelAdapter(Protocol):
    """Common evaluation contract for GMM-HMM, Conformers, and Whisper-tiny."""

    name: str
    protocol: str

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        """Predict logits or log-likelihoods for (B, 16000) float32 audio."""
        ...


def _format_snr_tag(snr_db: float) -> str:
    """Format SNR value into a filename-safe tag preserving fractions."""
    prefix = "m" if snr_db < 0 else ""
    mag = abs(float(snr_db))
    if mag.is_integer():
        return f"{prefix}{int(mag)}"
    mag_str = f"{mag:g}".replace(".", "p")
    return f"{prefix}{mag_str}"


def _run_batched_inference(
    adapter: KWSModelAdapter,
    waveforms: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = len(waveforms)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)
    chunks: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        batch = np.ascontiguousarray(
            waveforms[start : start + batch_size], dtype=np.float32
        )
        logits = adapter.predict_logits(batch)
        chunks.append(np.asarray(logits, dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _build_noisy_waveforms(
    clean_waveforms: np.ndarray,
    domain_schedule: pd.DataFrame,
    noise_bank: dict[str, np.ndarray],
    snr_db: float,
) -> np.ndarray:
    n = len(clean_waveforms)
    if len(domain_schedule) != n:
        raise ValueError(
            f"Noise schedule length {len(domain_schedule)} != waveforms {n}."
        )
    ordered = domain_schedule.sort_values("clip_idx").reset_index(drop=True)
    out = np.empty_like(clean_waveforms, dtype=np.float32)
    for idx, row in ordered.iterrows():
        noise_arr = noise_bank[str(row["noise_id"])]
        noise_slice = extract_noise_slice(
            noise_arr, int(row["start_sample"]), CLIP_SAMPLES
        )
        out[idx] = mix_at_snr(clean_waveforms[idx], noise_slice, snr_db=snr_db)
    return out


def evaluate_snr_grid(
    adapter: KWSModelAdapter,
    clean_waveforms: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    noise_schedule_df: pd.DataFrame,
    noise_bank: dict[str, np.ndarray],
    snr_levels: Sequence[float] = (20.0, 10.0, 5.0, 0.0, -5.0),
    batch_size: int = 256,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate an adapter across Clean and domain x SNR noise conditions."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    clean_f32 = np.asarray(clean_waveforms, dtype=np.float32)
    y_true = np.asarray(labels, dtype=np.int64)
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    conditions: list[tuple[str, float | None]] = [("clean", None)]
    available_domains = [
        d
        for d in ("indomain", "ood")
        if d in set(noise_schedule_df["domain"].unique())
    ]
    for domain in available_domains:
        for snr in snr_levels:
            conditions.append((domain, float(snr)))

    results: dict[str, Any] = {
        "model_name": adapter.name,
        "protocol": adapter.protocol,
        "num_samples": int(len(y_true)),
        "conditions": [],
    }

    for domain, snr_db in conditions:
        if snr_db is None:
            cond_key = "clean"
            inputs = clean_f32
        else:
            snr_tag = _format_snr_tag(snr_db)
            cond_key = f"{domain}_snr_{snr_tag}db"
            dom_df = noise_schedule_df[noise_schedule_df["domain"] == domain]
            inputs = _build_noisy_waveforms(
                clean_f32, dom_df, noise_bank, snr_db=snr_db
            )

        if len(inputs) == 0:
            logits = np.empty((0, len(class_names)), dtype=np.float32)
            preds = np.empty((0,), dtype=np.int64)
        else:
            logits = _run_batched_inference(
                adapter, inputs, batch_size=batch_size
            )
            preds = np.argmax(logits, axis=1).astype(np.int64)
        metrics = compute_classification_metrics(
            y_true, preds, class_names=class_names
        )

        if out_path is not None:
            logits_f16 = np.clip(logits, -65504.0, 65504.0).astype(np.float16)
            np.savez_compressed(
                out_path / f"preds_{cond_key}.npz",
                y_true=y_true,
                y_pred=preds,
                logits=logits_f16,
            )

        results["conditions"].append(
            {
                "condition": cond_key,
                "domain": domain,
                "snr_db": snr_db,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "minimal_pairs": metrics["minimal_pairs"],
                "per_class_accuracy": metrics["per_class_accuracy"],
                "confusion_matrix": metrics["confusion_matrix"],
            }
        )

    if out_path is not None:
        with (out_path / "eval_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

    return results
