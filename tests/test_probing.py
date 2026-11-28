"""Unit and synthetic end-to-end tests for Exp 3 representation probing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from speech_kws.data.constants import CLASSES_12, CLASSES_35, CLIP_SAMPLES
from speech_kws.data.manifests import LABEL_TO_IDX_12, LABEL_TO_IDX_35
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.eval.probing import (
    build_within_split_speaker_partition,
    extract_classical_targets,
    extract_conformer_taps,
    linear_probe_with_control,
    regularized_cca_pwcca,
    ridge_r2_score,
)
from speech_kws.models import ConformerKWS, LogMelFrontend
from speech_kws.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str) -> ModuleType:
    script_path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regularized_cca_pwcca_invariants() -> None:
    """CCA/PWCCA approaches 1 for linear transforms, ~0 for noise."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 12))
    proj = rng.standard_normal((12, 6))
    y_lin = x @ proj + 1e-4 * rng.standard_normal((2000, 6))
    y_ind = rng.standard_normal((2000, 6))

    res_lin = regularized_cca_pwcca(x, y_lin, reg=1e-4)
    res_ind = regularized_cca_pwcca(x, y_ind, reg=1e-4)

    assert res_lin["mean_cca"] > 0.99
    assert res_lin["pwcca"] > 0.99
    assert 0.0 <= res_ind["mean_cca"] < 0.15
    assert 0.0 <= res_ind["pwcca"] < 0.15

    # Zero-variance column should not produce NaNs.
    y_const = y_lin.copy()
    y_const[:, 0] = 5.0
    res_const = regularized_cca_pwcca(x, y_const, reg=1e-4)
    assert np.isfinite(res_const["mean_cca"])
    assert np.isfinite(res_const["pwcca"])


def test_ridge_r2_and_linear_probe_selectivity() -> None:
    """Ridge R^2 recovers linear maps and probe separates task/control."""
    rng = np.random.default_rng(42)
    x_tr = rng.standard_normal((400, 10))
    x_te = rng.standard_normal((200, 10))
    w = rng.standard_normal((10, 4))
    y_tr = x_tr @ w + 0.05 * rng.standard_normal((400, 4))
    y_te = x_te @ w + 0.05 * rng.standard_normal((200, 4))

    r2 = ridge_r2_score(x_tr, y_tr, x_te, y_te, alpha=1.0)
    assert r2["mean_r2"] > 0.98
    assert r2["variance_weighted_r2"] > 0.98

    # Linearly separable 4-class embeddings vs independent random control.
    centers = np.eye(4, 10) * 4.0
    lbl_tr = rng.integers(0, 4, size=200)
    lbl_te = rng.integers(0, 4, size=100)
    emb_tr = centers[lbl_tr] + 0.3 * rng.standard_normal((200, 10))
    emb_te = centers[lbl_te] + 0.3 * rng.standard_normal((100, 10))
    ctrl_tr = rng.integers(0, 4, size=200)
    ctrl_te = rng.integers(0, 4, size=100)

    probe = linear_probe_with_control(
        emb_tr, lbl_tr, emb_te, lbl_te, ctrl_tr, ctrl_te, seed=42
    )
    assert probe["task_acc"] > 0.95
    assert probe["selectivity"] > 0.50


def test_within_split_speaker_partition_disjoint_and_deterministic() -> None:
    """Speaker partition has zero clip overlap and retains every speaker."""
    rows = []
    for spk_i in range(6):
        n_clips = 10 if spk_i < 4 else 3
        for u in range(n_clips):
            rows.append(
                {
                    "speaker_id": f"spk_{spk_i:02d}",
                    "word": CLASSES_35[u % 5],
                    "label_35": u % 5,
                }
            )
    df = pd.DataFrame(rows)
    tr1, te1, spks1 = build_within_split_speaker_partition(
        df, min_clips_per_speaker=8, max_speakers=3, train_frac=0.7, seed=42
    )
    tr2, te2, spks2 = build_within_split_speaker_partition(
        df, min_clips_per_speaker=8, max_speakers=3, train_frac=0.7, seed=42
    )
    assert spks1 == spks2
    assert len(spks1) == 3
    assert np.array_equal(tr1, tr2)
    assert np.array_equal(te1, te2)
    assert set(tr1.tolist()).isdisjoint(set(te1.tolist()))
    assert set(df.iloc[tr1]["speaker_id"]) == set(spks1)
    assert set(df.iloc[te1]["speaker_id"]) == set(spks1)


def test_extract_taps_and_run_probing_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test of Exp 3 probing runner on synthetic checkpoint."""
    data_root = tmp_path / "data"
    gsc_dir = data_root / "raw" / "gsc"
    manifests_dir = data_root / "manifests"
    cache_dir = data_root / "cache"
    run_dir = tmp_path / "runs" / "mel_smoke"
    for d in (manifests_dir, cache_dir, run_dir / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)

    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / 16000.0
    rows: list[dict[str, object]] = []
    words_subset = CLASSES_35[:4]
    for spk_idx in range(3):
        spk = f"spkV{spk_idx:02d}"
        for utt in range(4):
            word = words_subset[utt % len(words_subset)]
            word_dir = gsc_dir / word
            word_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{spk}_nohash_{utt}.wav"
            freq = 300.0 + 120.0 * (utt % len(words_subset)) + 30.0 * spk_idx
            wav = 0.25 * np.sin(2.0 * np.pi * freq * t)
            wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
            sf.write(word_dir / fname, wav_i16, 16000, subtype="PCM_16")
            lbl12 = word if word in CLASSES_12[:10] else "unknown"
            rows.append(
                {
                    "rel_path": f"{word}/{fname}",
                    "split": "val",
                    "word": word,
                    "label_35": LABEL_TO_IDX_35[word],
                    "label_12_name": lbl12,
                    "label_12": LABEL_TO_IDX_12[lbl12],
                    "speaker_id": spk,
                    "utterance_idx": utt,
                    "num_samples": CLIP_SAMPLES,
                    "sample_rate": 16000,
                    "duration_sec": 1.0,
                }
            )

    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(manifests_dir / "gsc_v2_manifest.csv", index=False)
    build_or_load_split_cache(
        manifest_df, split="val", gsc_dir=gsc_dir, cache_dir=cache_dir
    )

    # Verify tap extraction + classical target frame alignment.
    model = ConformerKWS(
        frontend=LogMelFrontend(),
        num_classes=len(CLASSES_35),
        input_dim=80,
        num_heads=4,
        ffn_dim=32,
        num_layers=1,
        depthwise_conv_kernel_size=15,
    )
    sample_wavs = np.zeros((2, CLIP_SAMPLES), dtype=np.float32)
    sample_wavs[0] = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    sample_wavs[1] = 0.2 * np.sin(2.0 * np.pi * 880.0 * t)
    taps = extract_conformer_taps(model, sample_wavs, torch.device("cpu"))
    targets = extract_classical_targets(sample_wavs)
    assert set(taps.keys()) == {"frontend", "layer_0_mhsa", "layer_0_conv"}
    assert taps["frontend"].shape == (2, 101, 80)
    assert targets["mfcc"].shape == (2, 101, 39)
    assert targets["plp"].shape == (2, 101, 13)
    assert targets["lpcc"].shape == (2, 101, 16)

    cfg = load_config(
        REPO_ROOT / "configs" / "mel_conformer.yaml",
        overrides=[
            "conformer.num_layers=1",
            "conformer.ffn_dim=32",
            "conformer.depthwise_conv_kernel_size=15",
            f"paths.gsc_dir={gsc_dir}",
            f"paths.manifests_dir={manifests_dir}",
            f"paths.cache_dir={cache_dir}",
        ],
    )
    ckpt_path = run_dir / "checkpoints" / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "num_classes": len(CLASSES_35),
            "model_name": "mel_smoke",
        },
        ckpt_path,
    )

    probe_mod = _load_script("run_probing")
    out_dir = run_dir / "probing_val"
    summary = probe_mod.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--split",
            "val",
            "--max-cca-clips",
            "8",
            "--min-clips-per-speaker",
            "4",
            "--max-speakers",
            "3",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "probing_summary.json").exists()
    saved = json.loads(
        (out_dir / "probing_summary.json").read_text(encoding="utf-8")
    )
    assert saved["n_discrete_speakers"] == 3
    assert saved["random_baseline_layers"] is not None
    for tap_key in ("frontend", "layer_0_mhsa", "layer_0_conv"):
        assert tap_key in summary["layers"]
        for feat in ("mfcc", "plp", "lpcc"):
            pwcca = summary["layers"][tap_key]["continuous"][feat]["pwcca"]
            assert 0.0 <= pwcca <= 1.0
        assert (
            0.0 <= summary["layers"][tap_key]["word_probe"]["task_acc"] <= 1.0
        )
        assert (
            0.0
            <= summary["layers"][tap_key]["speaker_probe"]["task_acc"]
            <= 1.0
        )
