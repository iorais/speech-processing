"""Unit tests for McNemar test, filterbank JSD, minimal pairs, and SNR grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from speech_kws.data import CLASSES_35, CLIP_SAMPLES
from speech_kws.eval import (
    benchmark_latency,
    compute_classification_metrics,
    evaluate_snr_grid,
    filterbank_jsd,
    mcnemar_test,
)
from speech_kws.eval.runner import _run_batched_inference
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

    # Balanced large discordant count >= 25 -> chi2, exact tie statistic == 0.0
    y_big = np.zeros(60, dtype=np.int64)
    pa = np.zeros(60, dtype=np.int64)
    pb = np.zeros(60, dtype=np.int64)
    pb[:15] = 1
    pa[15:30] = 1
    res_tie = mcnemar_test(y_big, pa, pb)
    assert res_tie["exact"] is False
    assert res_tie["statistic"] == pytest.approx(0.0)
    assert res_tie["p_value"] == pytest.approx(1.0)

    # |b - c| == 1 (13 vs 12) -> Edwards continuity correction clamps to 0.0
    pa_one = np.zeros(60, dtype=np.int64)
    pb_one = np.zeros(60, dtype=np.int64)
    pb_one[:13] = 1
    pa_one[13:25] = 1
    res_one = mcnemar_test(y_big, pa_one, pb_one)
    assert res_one["exact"] is False
    assert res_one["n_a_only_correct"] == 13
    assert res_one["n_b_only_correct"] == 12
    assert res_one["statistic"] == pytest.approx(0.0)
    assert res_one["p_value"] == pytest.approx(1.0)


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


def test_eval_metrics_empty_and_validation() -> None:
    empty_metrics = compute_classification_metrics(
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        CLASSES_35,
    )
    assert empty_metrics["num_samples"] == 0
    assert empty_metrics["accuracy"] == 0.0
    assert empty_metrics["macro_f1"] == 0.0
    assert len(empty_metrics["confusion_matrix"]) == len(CLASSES_35)
    assert all(v is None for v in empty_metrics["per_class_accuracy"].values())

    with pytest.raises(ValueError, match="trials"):
        benchmark_latency(lambda: None, warmup=0, trials=0, sync_mps=False)
    with pytest.raises(ValueError, match="warmup"):
        benchmark_latency(lambda: None, warmup=-1, trials=1, sync_mps=False)


def test_filterbank_jsd_rejects_nonfinite() -> None:
    finite = np.ones((4, 16), dtype=np.float64)
    nan_arr = np.full((4, 16), np.nan, dtype=np.float64)
    inf_arr = np.full((4, 16), np.inf, dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        filterbank_jsd(finite, nan_arr)
    with pytest.raises(ValueError, match="finite"):
        filterbank_jsd(inf_arr, finite)


def test_runner_empty_batch_fractional_snr_and_float16_clip(
    tmp_path: Path,
) -> None:
    class OverflowAdapter:
        name = "overflow"
        protocol = "35class"

        def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
            logits = np.full(
                (len(waveforms), len(CLASSES_35)), -80000.0, dtype=np.float32
            )
            logits[:, 0] = 70000.0
            logits[:, 1] = 70001.0
            return logits

    adapter = OverflowAdapter()
    empty_wavs = np.empty((0, CLIP_SAMPLES), dtype=np.float32)
    empty_sched = pd.DataFrame(
        columns=["clip_idx", "rel_path", "domain", "noise_id", "start_sample"]
    )
    with pytest.raises(ValueError, match="batch_size"):
        _run_batched_inference(adapter, empty_wavs, batch_size=0)
    assert _run_batched_inference(adapter, empty_wavs, batch_size=2).shape == (
        0,
        0,
    )
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_snr_grid(
            adapter=adapter,
            clean_waveforms=empty_wavs,
            labels=np.empty(0, dtype=np.int64),
            class_names=CLASSES_35,
            noise_schedule_df=empty_sched,
            noise_bank={},
            batch_size=0,
        )

    empty_res = evaluate_snr_grid(
        adapter=adapter,
        clean_waveforms=empty_wavs,
        labels=np.empty(0, dtype=np.int64),
        class_names=CLASSES_35,
        noise_schedule_df=empty_sched,
        noise_bank={},
        snr_levels=(10.0,),
        batch_size=2,
        output_dir=tmp_path / "empty_eval",
    )
    assert empty_res["num_samples"] == 0
    assert empty_res["conditions"][0]["accuracy"] == 0.0

    wavs = np.zeros((2, CLIP_SAMPLES), dtype=np.float32)
    labels = np.array([1, 1], dtype=np.int64)
    sched = pd.DataFrame(
        [
            {
                "clip_idx": i,
                "rel_path": f"w/{i}.wav",
                "domain": "indomain",
                "noise_id": "n0",
                "start_sample": 0,
            }
            for i in range(2)
        ]
    )
    noise_bank = {"n0": np.ones(CLIP_SAMPLES * 2, dtype=np.float32) * 0.01}
    out_dir = tmp_path / "frac_eval"
    res = evaluate_snr_grid(
        adapter=adapter,
        clean_waveforms=wavs,
        labels=labels,
        class_names=CLASSES_35,
        noise_schedule_df=sched,
        noise_bank=noise_bank,
        snr_levels=(10.0, 10.5, -2.5, -5.0),
        batch_size=2,
        output_dir=out_dir,
    )
    cond_keys = [c["condition"] for c in res["conditions"]]
    assert cond_keys == [
        "clean",
        "indomain_snr_10db",
        "indomain_snr_10p5db",
        "indomain_snr_m2p5db",
        "indomain_snr_m5db",
    ]
    assert res["conditions"][0]["accuracy"] == pytest.approx(1.0)
    clean_npz = np.load(out_dir / "preds_clean.npz")
    assert clean_npz["logits"].dtype == np.float16
    assert np.all(np.isfinite(clean_npz["logits"]))
    assert np.all(clean_npz["y_pred"] == 1)
    assert (out_dir / "preds_indomain_snr_10p5db.npz").is_file()
    assert (out_dir / "preds_indomain_snr_m2p5db.npz").is_file()
