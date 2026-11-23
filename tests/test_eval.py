"""Unit tests for McNemar test, filterbank JSD, minimal pairs, and SNR grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from speech_kws.data import CLASSES_35, CLIP_SAMPLES
from speech_kws.eval import (
    compute_classification_metrics,
    evaluate_snr_grid,
    filterbank_jsd,
    mcnemar_test,
)
from speech_kws.models import SincNetFrontend


def test_mcnemar_exact_and_asymptotic() -> None:
    y_true = np.zeros(40, dtype=np.int64)
    # 20 samples where A right / B wrong; 2 where A wrong / B right (< 25)
    pred_a = np.zeros(40, dtype=np.int64)
    pred_b = np.zeros(40, dtype=np.int64)
    pred_b[:20] = 1
    pred_a[20:22] = 1
    res_sig = mcnemar_test(y_true, pred_a, pred_b)
    assert res_sig["exact"] is True
    assert res_sig["n_a_only_correct"] == 20
    assert res_sig["n_b_only_correct"] == 2
    assert res_sig["p_value"] < 0.001

    # Balanced large discordant count >= 25 -> chi2, non-significant
    y_big = np.zeros(60, dtype=np.int64)
    pa = np.zeros(60, dtype=np.int64)
    pb = np.zeros(60, dtype=np.int64)
    pb[:15] = 1
    pa[15:30] = 1
    res_tie = mcnemar_test(y_big, pa, pb)
    assert res_tie["exact"] is False
    assert res_tie["p_value"] > 0.8


def test_filterbank_jsd() -> None:
    fe = SincNetFrontend(init_mode="mel")
    mag_init = fe.frequency_responses(n_fft=2048)
    same = filterbank_jsd(mag_init, mag_init)
    assert same["mean_jsd"] == pytest.approx(0.0, abs=1e-7)

    with torch_no_grad_shift(fe):
        pass
    mag_shifted = fe.frequency_responses(n_fft=2048)
    diff = filterbank_jsd(mag_init, mag_shifted)
    assert 0.0 < diff["mean_jsd"] <= 1.0


class torch_no_grad_shift:
    def __init__(self, fe: SincNetFrontend) -> None:
        self.fe = fe

    def __enter__(self) -> None:
        self.fe.alpha.data.add_(0.5)

    def __exit__(self, *args: object) -> None:
        return None


def test_minimal_pair_metrics_and_snr_grid_runner(tmp_path: Path) -> None:
    tree_idx = CLASSES_35.index("tree")
    three_idx = CLASSES_35.index("three")
    y_true = np.array(
        [tree_idx, tree_idx, three_idx, three_idx], dtype=np.int64
    )
    y_pred = np.array(
        [tree_idx, three_idx, three_idx, tree_idx], dtype=np.int64
    )
    metrics = compute_classification_metrics(y_true, y_pred, CLASSES_35)
    assert metrics["accuracy"] == pytest.approx(0.5)
    mp = metrics["minimal_pairs"]["tree_vs_three"]
    assert mp["a_as_b_count"] == 1
    assert mp["b_as_a_count"] == 1
    assert mp["a_as_b_rate"] == pytest.approx(0.5)

    class DummyAdapter:
        name = "dummy"
        protocol = "35class"

        def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
            logits = np.zeros(
                (len(waveforms), len(CLASSES_35)), dtype=np.float32
            )
            logits[:, tree_idx] = 1.0
            return logits

    clean_wavs = (
        np.random.default_rng(0)
        .normal(0, 0.1, size=(4, CLIP_SAMPLES))
        .astype(np.float32)
    )
    sched = pd.DataFrame(
        [
            {
                "clip_idx": i,
                "rel_path": f"w/{i}.wav",
                "domain": "indomain",
                "noise_id": "n0",
                "start_sample": 0,
            }
            for i in range(4)
        ]
    )
    noise_bank = {
        "n0": np.random.default_rng(1)
        .normal(0, 0.05, size=CLIP_SAMPLES * 2)
        .astype(np.float32)
    }
    out_dir = tmp_path / "eval_out"
    res = evaluate_snr_grid(
        adapter=DummyAdapter(),
        clean_waveforms=clean_wavs,
        labels=y_true,
        class_names=CLASSES_35,
        noise_schedule_df=sched,
        noise_bank=noise_bank,
        snr_levels=(20.0, 0.0),
        batch_size=2,
        output_dir=out_dir,
    )
    assert len(res["conditions"]) == 3
    assert (out_dir / "eval_summary.json").is_file()
    assert (out_dir / "preds_clean.npz").is_file()
    assert (out_dir / "preds_indomain_snr_0db.npz").is_file()
    summary = json.loads(
        (out_dir / "eval_summary.json").read_text(encoding="utf-8")
    )
    assert summary["conditions"][0]["accuracy"] == pytest.approx(0.5)
