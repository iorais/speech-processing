"""Unit tests for the canonical 12-class clean anchor evaluator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from speech_kws.data.constants import CLASSES_12, CLIP_SAMPLES

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_eval_12class() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "eval_12class_anchor.py"
    spec = importlib.util.spec_from_file_location(
        "_test_eval_12class_anchor", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_silence_test_waveforms_respects_gain_and_length() -> None:
    """Silence test waveforms apply gain scaling and exact CLIP_SAMPLES len."""
    mod = _load_eval_12class()
    noise_bank = {"tap": np.ones(CLIP_SAMPLES * 2, dtype=np.float32)}
    sil_df = pd.DataFrame(
        [
            {"noise_id": "tap", "start_sample": 0, "gain": 0.05},
            {"noise_id": "tap", "start_sample": 100, "gain": 0.10},
        ]
    )
    wavs, labels = mod.build_silence_test_waveforms(sil_df, noise_bank)
    assert wavs.shape == (2, CLIP_SAMPLES)
    assert np.allclose(wavs[0], 0.05, atol=1e-6)
    assert np.allclose(wavs[1], 0.10, atol=1e-6)
    assert np.all(labels == CLASSES_12.index("silence"))


def test_select_warden_balanced_indices_retains_all_core_and_exact_unk() -> (
    None
):
    """Balanced selector keeps all core-10 clips and exact target unknowns."""
    mod = _load_eval_12class()
    unk_id = CLASSES_12.index("unknown")
    labels = np.array(
        [0, 1, 2, unk_id, unk_id, unk_id, unk_id, 5], dtype=np.int64
    )
    idx1 = mod.select_warden_balanced_indices(
        labels, n_unknown_target=2, seed=42
    )
    idx2 = mod.select_warden_balanced_indices(
        labels, n_unknown_target=2, seed=42
    )
    assert np.array_equal(idx1, idx2)
    assert len(idx1) == 6
    assert np.sum(labels[idx1] < unk_id) == 4
    assert np.sum(labels[idx1] == unk_id) == 2


def test_score_subset_returns_unknown_and_silence_recalls() -> None:
    """_score_subset maps per_class_accuracy to unknown and silence recalls."""
    mod = _load_eval_12class()
    y_true = np.arange(len(CLASSES_12), dtype=np.int64)
    y_pred = y_true.copy()
    scored = mod._score_subset(y_true, y_pred)
    assert scored["accuracy"] == 1.0
    assert scored["unknown_recall"] == 1.0
    assert scored["silence_recall"] == 1.0
