"""Unit tests for SNR mixing, time shift, filename parsing, and split tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from speech_kws.data import (
    CLASSES_35,
    CLIP_SAMPLES,
    SAMPLE_RATE,
    Balanced12ClassSampler,
    assert_speaker_disjoint,
    extract_noise_slice,
    mix_at_snr,
    parse_gsc_filename,
    random_time_shift,
)


def test_mix_at_snr_exact_levels() -> None:
    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    clean = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.3, size=CLIP_SAMPLES).astype(np.float32)

    for target_snr in (20.0, 10.0, 5.0, 0.0, -5.0):
        mixed = mix_at_snr(clean, noise, snr_db=target_snr)
        assert mixed.dtype == np.float32
        assert mixed.shape == clean.shape
        added_noise = mixed - clean
        p_sig = float(np.mean(clean.astype(np.float64) ** 2))
        p_noi = float(np.mean(added_noise.astype(np.float64) ** 2))
        measured_snr = 10.0 * np.log10(p_sig / p_noi)
        assert abs(measured_snr - target_snr) < 1e-3


def test_mix_at_snr_silent_edge_case() -> None:
    clean = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    noise = np.ones(CLIP_SAMPLES, dtype=np.float32) * 0.1
    mixed = mix_at_snr(clean, noise, snr_db=0.0)
    assert np.all(np.isfinite(mixed))
    assert np.allclose(mixed, 0.0)


def test_random_time_shift_and_noise_slice() -> None:
    wav = np.arange(CLIP_SAMPLES, dtype=np.float32)
    shifted = random_time_shift(
        wav, max_shift_samples=1600, rng=np.random.default_rng(7)
    )
    assert shifted.shape == wav.shape
    assert shifted.dtype == np.float32

    noise_long = np.arange(5000, dtype=np.float32)
    sliced = extract_noise_slice(noise_long, start_sample=4500, length=1000)
    assert sliced.shape == (1000,)
    assert sliced[0] == 4500.0
    assert sliced[500] == 0.0


def test_parse_gsc_filename() -> None:
    spk, idx = parse_gsc_filename("0a7c2a8d_nohash_3.wav")
    assert spk == "0a7c2a8d"
    assert idx == 3
    with pytest.raises(ValueError):
        parse_gsc_filename("invalid_filename.wav")


def test_real_manifests_speaker_and_noise_disjoint() -> None:
    manifest_path = Path("data/manifests/gsc_v2_manifest.csv")
    noise_path = Path("data/manifests/noise_manifest.json")
    schedule_path = Path("data/manifests/eval_noise_schedule.csv")
    if not manifest_path.is_file():
        pytest.skip("Real dataset manifests not yet generated.")

    df = pd.read_csv(manifest_path)
    audit = assert_speaker_disjoint(df)
    assert audit["overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert set(df["word"].unique()) == set(CLASSES_35)
    assert audit["total_clips"] == 105_829

    noise_manifest = json.loads(noise_path.read_text(encoding="utf-8"))
    by_part: dict[str, set[str]] = {}
    for entry in noise_manifest["entries"]:
        by_part.setdefault(entry["partition"], set()).add(entry["noise_id"])
    assert len(by_part["train"] & by_part["test_indomain"]) == 0
    assert len(by_part["train"] & by_part.get("test_ood", set())) == 0
    assert len(by_part["train"]) == 4
    assert len(by_part["test_indomain"]) == 2

    sched_df = pd.read_csv(schedule_path)
    test_n = audit["split_clips"]["test"]
    for dom in sched_df["domain"].unique():
        assert len(sched_df[sched_df["domain"] == dom]) == test_n


def test_balanced_12class_sampler_validates_unknown_frac() -> None:
    labels = np.array([0, 10], dtype=np.int64)
    for bad_frac in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="unknown_frac"):
            Balanced12ClassSampler(labels, unknown_frac=bad_frac)
