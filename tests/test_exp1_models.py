"""Unit and synthetic smoke tests for Exp 1 models, trainers, and eval."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import yaml

from speech_kws.data.constants import CLASSES_12, CLASSES_35, CLIP_SAMPLES
from speech_kws.data.datasets import GSCWaveformDataset
from speech_kws.data.manifests import LABEL_TO_IDX_12, LABEL_TO_IDX_35
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.models.gmm_hmm import GMMHMMCWS, build_bakis_topology
from speech_kws.models.spec_augment import (
    SpecAugment2D,
    build_spec_augment_from_config,
)
from speech_kws.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(script_name: str) -> ModuleType:
    script_path = REPO_ROOT / "scripts" / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(
        f"_test_{script_name}", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_synthetic_exp1_workspace(
    tmp_path: Path, clips_per_class: int = 1
) -> dict[str, Path]:
    """Create a tiny speaker-disjoint GSC-like dataset and manifests."""
    data_root = tmp_path / "data"
    gsc_dir = data_root / "raw" / "gsc"
    noise_dir = data_root / "raw" / "noise"
    manifests_dir = data_root / "manifests"
    cache_dir = data_root / "cache"
    runs_root = tmp_path / "runs"

    noise_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / 16000.0
    rows: list[dict[str, object]] = []
    for split, spk_prefix in (
        ("train", "spkT"),
        ("val", "spkV"),
        ("test", "spkE"),
    ):
        for word_idx, word in enumerate(CLASSES_35):
            word_dir = gsc_dir / word
            word_dir.mkdir(parents=True, exist_ok=True)
            for utt_idx in range(clips_per_class):
                fname = f"{spk_prefix}{word_idx:02d}_nohash_{utt_idx}.wav"
                rel_path = f"{word}/{fname}"
                freq = 300.0 + 18.0 * float(word_idx) + 5.0 * float(utt_idx)
                wav = 0.25 * np.sin(2.0 * np.pi * freq * t)
                wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
                sf.write(word_dir / fname, wav_i16, 16000, subtype="PCM_16")
                lbl12_name = word if word in CLASSES_12[:10] else "unknown"
                rows.append(
                    {
                        "rel_path": rel_path,
                        "split": split,
                        "word": word,
                        "label_35": LABEL_TO_IDX_35[word],
                        "label_12_name": lbl12_name,
                        "label_12": LABEL_TO_IDX_12[lbl12_name],
                        "speaker_id": f"{spk_prefix}{word_idx:02d}",
                        "utterance_idx": utt_idx,
                        "num_samples": CLIP_SAMPLES,
                        "sample_rate": 16000,
                        "duration_sec": 1.0,
                    }
                )

    manifest_df = pd.DataFrame(rows)
    manifest_path = manifests_dir / "gsc_v2_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    for split in ("train", "val", "test"):
        build_or_load_split_cache(
            manifest_df, split=split, gsc_dir=gsc_dir, cache_dir=cache_dir
        )

    rng = np.random.default_rng(123)
    train_noise = (0.05 * rng.standard_normal(CLIP_SAMPLES * 2)).astype(
        np.float32
    )
    test_noise = (0.05 * rng.standard_normal(CLIP_SAMPLES * 2)).astype(
        np.float32
    )
    train_noise_path = noise_dir / "train_white.wav"
    test_noise_path = noise_dir / "test_tap.wav"
    sf.write(train_noise_path, train_noise, 16000, subtype="FLOAT")
    sf.write(test_noise_path, test_noise, 16000, subtype="FLOAT")

    noise_manifest = {
        "sample_rate": 16000,
        "entries": [
            {
                "noise_id": "train_white",
                "partition": "train",
                "domain": "gsc_train",
                "path": "raw/noise/train_white.wav",
                "num_samples": len(train_noise),
                "sample_rate": 16000,
                "duration_sec": 2.0,
            },
            {
                "noise_id": "test_tap",
                "partition": "test_indomain",
                "domain": "indomain",
                "path": "raw/noise/test_tap.wav",
                "num_samples": len(test_noise),
                "sample_rate": 16000,
                "duration_sec": 2.0,
            },
        ],
    }
    with (manifests_dir / "noise_manifest.json").open(
        "w", encoding="utf-8"
    ) as fh:
        json.dump(noise_manifest, fh, indent=2)

    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    schedule_rows = [
        {
            "clip_idx": int(idx),
            "rel_path": row["rel_path"],
            "domain": "indomain",
            "noise_id": "test_tap",
            "start_sample": 0,
        }
        for idx, row in test_df.iterrows()
    ]
    pd.DataFrame(schedule_rows).to_csv(
        manifests_dir / "eval_noise_schedule.csv", index=False
    )

    return {
        "data_root": data_root,
        "gsc_dir": gsc_dir,
        "manifests_dir": manifests_dir,
        "cache_dir": cache_dir,
        "runs_root": runs_root,
    }


def _make_synthetic_word_bank(
    clips_per_class: int = 2,
) -> dict[str, np.ndarray]:
    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / 16000.0
    rng = np.random.default_rng(7)
    bank: dict[str, np.ndarray] = {}
    for idx, word in enumerate(CLASSES_35):
        clips = []
        for c in range(clips_per_class):
            freq = 320.0 + 15.0 * float(idx) + 8.0 * float(c)
            wav = 0.3 * np.sin(2.0 * np.pi * freq * t)
            wav += 0.01 * rng.standard_normal(CLIP_SAMPLES).astype(np.float32)
            clips.append(wav.astype(np.float32))
        bank[word] = np.stack(clips, axis=0)
    return bank


def test_build_bakis_topology_and_validation() -> None:
    startprob, transmat = build_bakis_topology(6)
    assert startprob.shape == (6,)
    assert startprob[0] == pytest.approx(1.0)
    assert np.all(startprob[1:] == 0.0)
    assert np.all(np.tril(transmat, k=-1) == 0.0)
    assert np.all(np.triu(transmat, k=2) == 0.0)
    assert np.allclose(transmat.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        build_bakis_topology(0)


def test_gmm_hmm_bakis_zero_preservation_and_min_covar() -> None:
    word_bank = _make_synthetic_word_bank(clips_per_class=2)
    rng = np.random.default_rng(99)
    silence = (0.02 * rng.standard_normal((6, CLIP_SAMPLES))).astype(np.float32)

    model = GMMHMMCWS(
        protocol="35class",
        word_states=6,
        silence_states=3,
        n_mix=2,
        min_covar=1.0e-3,
        n_iter=3,
        num_workers=1,
        seed=42,
    )
    model.fit(word_bank, silence_waveforms=silence)

    assert len(model.word_hmms_) == len(CLASSES_35)
    assert model.silence_hmm_ is not None

    for word in CLASSES_35:
        hmm = model.word_hmms_[word]
        assert hmm.startprob_[0] == pytest.approx(1.0)
        assert np.all(hmm.startprob_[1:] == 0.0)
        assert np.all(np.tril(hmm.transmat_, k=-1) == 0.0)
        assert np.all(np.triu(hmm.transmat_, k=2) == 0.0)
        assert np.allclose(hmm.transmat_.sum(axis=1), 1.0)
        assert np.all(hmm.covars_ >= 1.0e-3)
        assert np.all(np.isfinite(hmm.covars_))
        assert np.allclose(hmm.weights_.sum(axis=1), 1.0)

    sil = model.silence_hmm_
    assert sil.n_components == 3
    assert sil.startprob_[0] == pytest.approx(1.0)
    assert np.all(sil.startprob_[1:] == 0.0)
    assert np.all(np.tril(sil.transmat_, k=-1) == 0.0)
    assert np.all(np.triu(sil.transmat_, k=2) == 0.0)
    assert np.all(sil.covars_ >= 1.0e-3)


def test_gmm_hmm_adapter_finite_float16_and_save_load(tmp_path: Path) -> None:
    word_bank = _make_synthetic_word_bank(clips_per_class=2)
    rng = np.random.default_rng(11)
    silence = (0.02 * rng.standard_normal((6, CLIP_SAMPLES))).astype(np.float32)

    model = GMMHMMCWS(
        protocol="35class",
        word_states=4,
        silence_states=3,
        n_mix=2,
        min_covar=1.0e-3,
        n_iter=2,
        num_workers=1,
        seed=42,
    )
    model.fit(word_bank, silence_waveforms=silence)

    probe = np.stack(
        [
            np.zeros(CLIP_SAMPLES, dtype=np.float32),
            word_bank["yes"][0],
            word_bank["stop"][0],
            word_bank["zero"][0],
        ],
        axis=0,
    )
    logits_35 = model.predict_logits(probe)
    assert logits_35.shape == (4, 35)
    assert logits_35.dtype == np.float32
    assert np.all(np.isfinite(logits_35))
    assert np.allclose(logits_35.max(axis=1), 0.0, atol=1e-5)
    logits_f16 = logits_35.astype(np.float16)
    assert np.all(np.isfinite(logits_f16))

    ckpt = tmp_path / "gmm_hmm.pkl"
    model.save(ckpt)
    loaded_35 = GMMHMMCWS.load(ckpt, num_workers=1)
    assert np.allclose(loaded_35.predict_logits(probe), logits_35)

    loaded_12 = GMMHMMCWS.load(ckpt, protocol="12class", num_workers=1)
    logits_12 = loaded_12.predict_logits(probe)
    assert logits_12.shape == (4, 12)
    assert logits_12.dtype == np.float32
    assert np.all(np.isfinite(logits_12.astype(np.float16)))
    assert np.allclose(logits_12.max(axis=1), 0.0, atol=1e-5)


def test_train_gmm_hmm_smoke(tmp_path: Path) -> None:
    train_gmm_hmm = _load_script_module("train_gmm_hmm")

    paths = _build_synthetic_exp1_workspace(tmp_path, clips_per_class=1)
    cfg_path = tmp_path / "gmm_smoke.yaml"
    cfg_data = {
        "experiment": {"name": "gmm_smoke", "seed": 42, "device": "cpu"},
        "paths": {k: str(v) for k, v in paths.items()},
        "audio": {
            "sample_rate": 16000,
            "clip_samples": CLIP_SAMPLES,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 40,
            "f_min": 50.0,
            "f_max": 8000.0,
        },
        "training": {"protocol": "35class"},
        "model": {
            "type": "gmm_hmm",
            "features": {
                "n_mfcc": 13,
                "n_mels": 40,
                "cmvn": True,
                "include_deltas": True,
            },
            "hmm": {
                "word_states": 2,
                "silence_states": 2,
                "n_mix": 1,
                "covariance_type": "diag",
                "min_covar": 1.0e-3,
                "n_iter": 2,
                "num_workers": 1,
            },
        },
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_data, fh, sort_keys=False)

    run_dir = tmp_path / "run_gmm"
    summary = train_gmm_hmm.main(
        [
            "--config",
            str(cfg_path),
            "--silence-clips",
            "6",
            "--run-dir",
            str(run_dir),
            "--eval-batch-size",
            "16",
        ]
    )

    assert (run_dir / "checkpoints" / "gmm_hmm.pkl").is_file()
    assert (run_dir / "train_summary.json").is_file()
    assert (run_dir / "resource_metrics.json").is_file()
    assert (run_dir / "eval" / "val_metrics.json").is_file()

    with (run_dir / "env_snapshot.json").open("r", encoding="utf-8") as fh:
        env_snap = json.load(fh)
    assert env_snap["git_sha"] is not None

    with (run_dir / "resource_metrics.json").open("r", encoding="utf-8") as fh:
        res_metrics = json.load(fh)
    assert res_metrics["rss_self_mib"] > 0.0
    assert summary["word_classes"] == 35
    assert summary["has_silence_hmm"] is True


def test_gmm_hmm_pool_fallback_and_cli_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import speech_kws.models.gmm_hmm as gmm_mod

    word_bank = _make_synthetic_word_bank(clips_per_class=1)
    model = GMMHMMCWS(
        protocol="35class",
        word_states=2,
        silence_states=2,
        n_mix=1,
        n_iter=2,
        num_workers=2,
        parallel_min_batch=1,
        seed=42,
    )

    def _deny_pool(*args: object, **kwargs: object) -> object:
        raise PermissionError("sandbox pool blocked")

    monkeypatch.setattr(gmm_mod, "ProcessPoolExecutor", _deny_pool)
    model.fit(word_bank)
    logits = model.predict_logits(word_bank["yes"])
    assert logits.shape == (1, 35)
    assert np.all(np.isfinite(logits.astype(np.float16)))

    train_gmm_hmm = _load_script_module("train_gmm_hmm")
    args = train_gmm_hmm.parse_args(
        [
            "--override",
            "model.hmm.n_iter=3",
            "training.protocol=12class",
            "--override",
            "experiment.seed=7",
        ]
    )
    assert args.override == [
        "model.hmm.n_iter=3",
        "training.protocol=12class",
        "experiment.seed=7",
    ]


def test_spec_augment_2d_train_vs_eval_and_edge_cases() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "mel_conformer.yaml")
    aug = build_spec_augment_from_config(cfg)
    assert aug is not None
    assert aug.time_mask_param == 20
    assert aug.num_time_masks == 2
    assert aug.freq_mask_param == 12
    assert aug.num_freq_masks == 2
    assert aug.iid_masks is True

    x = torch.ones(4, 101, 80, dtype=torch.float32)
    aug.eval()
    out_eval = aug(x)
    assert torch.equal(out_eval, x)

    torch.manual_seed(42)
    aug.train()
    out_train = aug(x)
    assert out_train.shape == (4, 101, 80)
    assert out_train.dtype == torch.float32
    assert out_train.is_contiguous()
    assert bool((out_train == 0.0).any())
    assert not torch.equal(out_train[0], out_train[1])

    # Short sequence (T=10 < time_mask_param=20) must not zero out all frames.
    short = torch.ones(2, 10, 8, dtype=torch.float32)
    out_short = aug(short)
    assert out_short.shape == (2, 10, 8)
    assert bool((out_short != 0.0).any())

    # Empty dimensions return safely without crashing.
    empty = torch.empty(2, 0, 80, dtype=torch.float32)
    assert aug(empty).shape == (2, 0, 80)

    with pytest.raises(ValueError):
        aug(torch.ones(101, 80))
    with pytest.raises(ValueError):
        SpecAugment2D(time_mask_param=-1)


def test_conformer_kws_adapter_from_checkpoint(tmp_path: Path) -> None:
    train_conformer = _load_script_module("train_conformer")
    for frontend in ("log_mel", "sincnet"):
        cfg = load_config(
            REPO_ROOT / "configs" / "mel_conformer.yaml",
            overrides=[
                f"model.frontend={frontend}",
                "conformer.num_layers=1",
                "conformer.ffn_dim=32",
            ],
        )
        model = train_conformer.build_conformer_from_config(cfg, num_classes=35)
        ckpt_path = tmp_path / f"{frontend}_best.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "protocol": "35class",
                "num_classes": 35,
                "model_name": f"test_{frontend}",
                "config": cfg,
            },
            ckpt_path,
        )
        adapter = train_conformer.ConformerKWSAdapter.from_checkpoint(
            ckpt_path, device="cpu"
        )
        assert adapter.protocol == "35class"
        logits = adapter.predict_logits(
            np.zeros((3, CLIP_SAMPLES), dtype=np.float32)
        )
        assert logits.shape == (3, 35)
        assert logits.dtype == np.float32
        assert np.all(np.isfinite(logits))
        empty_logits = adapter.predict_logits(
            np.empty((0, CLIP_SAMPLES), dtype=np.float32)
        )
        assert empty_logits.shape == (0, 35)


def test_worker_init_fn_rng_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_conformer = _load_script_module("train_conformer")
    paths = _build_synthetic_exp1_workspace(tmp_path, clips_per_class=1)
    manifest_df = pd.read_csv(paths["manifests_dir"] / "gsc_v2_manifest.csv")
    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(
        drop=True
    )
    train_i16 = build_or_load_split_cache(
        manifest_df,
        split="train",
        gsc_dir=paths["gsc_dir"],
        cache_dir=paths["cache_dir"],
    )

    ds0 = GSCWaveformDataset(
        manifest_df=train_df,
        protocol="35class",
        waveforms_int16=train_i16,
        augment=True,
        seed=42,
    )
    ds1 = GSCWaveformDataset(
        manifest_df=train_df,
        protocol="35class",
        waveforms_int16=train_i16,
        augment=True,
        seed=42,
    )

    epoch_counter = mp.Value("i", 0)
    worker_init = train_conformer.WorkerInitFn(
        base_seed=42, epoch_counter=epoch_counter
    )

    # Include negative int64 info.seed to verify SeedSequence masking.
    monkeypatch.setattr(
        torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(id=0, seed=-123456789, dataset=ds0),
    )
    worker_init(0)
    draw_w0_e0 = ds0.rng.random()

    monkeypatch.setattr(
        torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(id=1, seed=987654321, dataset=ds1),
    )
    worker_init(1)
    draw_w1_e0 = ds1.rng.random()
    assert draw_w0_e0 != draw_w1_e0

    epoch_counter.value = 1
    monkeypatch.setattr(
        torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(id=0, seed=-123456789, dataset=ds0),
    )
    worker_init(0)
    draw_w0_e1 = ds0.rng.random()
    assert draw_w0_e0 != draw_w0_e1


def test_train_conformer_smoke(tmp_path: Path) -> None:
    train_conformer = _load_script_module("train_conformer")
    paths = _build_synthetic_exp1_workspace(tmp_path, clips_per_class=1)
    cfg_path = tmp_path / "conformer_smoke.yaml"
    cfg_data = {
        "_base_": str(REPO_ROOT / "configs" / "mel_conformer.yaml"),
        "experiment": {"name": "conformer_smoke", "seed": 42, "device": "cpu"},
        "paths": {k: str(v) for k, v in paths.items()},
        "conformer": {
            "input_dim": 80,
            "num_heads": 4,
            "ffn_dim": 32,
            "num_layers": 1,
            "depthwise_conv_kernel_size": 7,
            "use_group_norm": True,
            "dropout": 0.1,
            "pooling": "mean",
        },
        "training": {
            "protocol": "35class",
            "epochs": 2,
            "batch_size": 8,
            "lr": 1.0e-3,
            "warmup_epochs": 5,
            "weight_decay": 1.0e-2,
            "max_shift_samples": 400,
            "noise_prob": 0.5,
            "snr_min_db": 0.0,
            "snr_max_db": 20.0,
        },
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_data, fh, sort_keys=False)

    run_dir = tmp_path / "run_conformer"
    summary = train_conformer.main(
        [
            "--config",
            str(cfg_path),
            "--num-workers",
            "0",
            "--run-dir",
            str(run_dir),
        ]
    )

    best_pt = run_dir / "checkpoints" / "best.pt"
    last_pt = run_dir / "checkpoints" / "last.pt"
    assert best_pt.is_file()
    assert last_pt.is_file()
    assert (run_dir / "train_summary.json").is_file()
    assert (run_dir / "resource_metrics.json").is_file()

    metrics_lines = (
        (run_dir / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(metrics_lines) == 2
    assert summary["epochs"] == 2

    adapter = train_conformer.ConformerKWSAdapter.from_checkpoint(
        best_pt, device="cpu"
    )
    logits = adapter.predict_logits(
        np.zeros((2, CLIP_SAMPLES), dtype=np.float32)
    )
    assert logits.shape == (2, 35)
    assert np.all(np.isfinite(logits))


def test_eval_snr_gmm_hmm_and_conformer_smoke(tmp_path: Path) -> None:
    train_gmm_hmm = _load_script_module("train_gmm_hmm")
    train_conformer = _load_script_module("train_conformer")
    eval_snr = _load_script_module("eval_snr")

    paths = _build_synthetic_exp1_workspace(tmp_path, clips_per_class=1)

    eval_cfg_path = tmp_path / "eval_smoke.yaml"
    eval_cfg = {
        "experiment": {"name": "eval_smoke", "seed": 42, "device": "cpu"},
        "paths": {k: str(v) for k, v in paths.items()},
        "eval": {
            "protocol": "35class",
            "batch_size": 16,
            "snr_levels_db": [10],
            "domains": ["indomain"],
            "latency_warmup": 1,
            "latency_trials": 2,
        },
    }
    with eval_cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(eval_cfg, fh, sort_keys=False)

    gmm_cfg_path = tmp_path / "gmm_smoke.yaml"
    gmm_cfg = {
        "experiment": {"name": "gmm_smoke", "seed": 42, "device": "cpu"},
        "paths": {k: str(v) for k, v in paths.items()},
        "audio": {
            "sample_rate": 16000,
            "clip_samples": CLIP_SAMPLES,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 40,
            "f_min": 50.0,
            "f_max": 8000.0,
        },
        "training": {"protocol": "35class"},
        "model": {
            "type": "gmm_hmm",
            "features": {
                "n_mfcc": 13,
                "n_mels": 40,
                "cmvn": True,
                "include_deltas": True,
            },
            "hmm": {
                "word_states": 2,
                "silence_states": 2,
                "n_mix": 1,
                "covariance_type": "diag",
                "min_covar": 1.0e-3,
                "n_iter": 2,
                "num_workers": 1,
            },
        },
    }
    with gmm_cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(gmm_cfg, fh, sort_keys=False)

    gmm_run = tmp_path / "run_gmm"
    train_gmm_hmm.main(
        [
            "--config",
            str(gmm_cfg_path),
            "--silence-clips",
            "4",
            "--run-dir",
            str(gmm_run),
            "--skip-val-eval",
        ]
    )

    gmm_eval_dir = tmp_path / "eval_gmm"
    gmm_res = eval_snr.main(
        [
            "--model-type",
            "gmm_hmm",
            "--checkpoint",
            str(gmm_run / "checkpoints" / "gmm_hmm.pkl"),
            "--eval-config",
            str(eval_cfg_path),
            "--output-dir",
            str(gmm_eval_dir),
        ]
    )
    assert (gmm_eval_dir / "eval_summary.json").is_file()
    assert (gmm_eval_dir / "resource_metrics.json").is_file()
    for fname in ("preds_clean.npz", "preds_indomain_snr_10db.npz"):
        npz = np.load(gmm_eval_dir / fname)
        assert npz["logits"].dtype == np.float16
        assert np.all(np.isfinite(npz["logits"]))
    assert gmm_res["latency_b1"]["batch_size"] == 1
    assert gmm_res["latency_b256"]["batch_size"] == 256
    assert gmm_res["memory"]["self_max_rss_mib"] > 0.0
    assert len(gmm_res["conditions"]) == 2
    assert all(c["clips_per_sec"] > 0.0 for c in gmm_res["conditions"])

    conf_cfg_path = tmp_path / "conf_smoke.yaml"
    conf_cfg = {
        "_base_": str(REPO_ROOT / "configs" / "mel_conformer.yaml"),
        "experiment": {"name": "conf_smoke", "seed": 42, "device": "cpu"},
        "paths": {k: str(v) for k, v in paths.items()},
        "conformer": {
            "input_dim": 80,
            "num_heads": 4,
            "ffn_dim": 32,
            "num_layers": 1,
            "depthwise_conv_kernel_size": 7,
            "use_group_norm": True,
            "dropout": 0.1,
            "pooling": "mean",
        },
        "training": {
            "protocol": "35class",
            "epochs": 1,
            "batch_size": 8,
            "lr": 1.0e-3,
            "warmup_epochs": 0,
            "weight_decay": 1.0e-2,
            "max_shift_samples": 0,
            "noise_prob": 0.0,
            "snr_min_db": 0.0,
            "snr_max_db": 20.0,
        },
    }
    with conf_cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(conf_cfg, fh, sort_keys=False)

    conf_run = tmp_path / "run_conf"
    train_conformer.main(
        [
            "--config",
            str(conf_cfg_path),
            "--num-workers",
            "0",
            "--run-dir",
            str(conf_run),
        ]
    )

    conf_eval_dir = tmp_path / "eval_conf"
    conf_res = eval_snr.main(
        [
            "--model-type",
            "conformer",
            "--checkpoint",
            str(conf_run / "checkpoints" / "best.pt"),
            "--eval-config",
            str(eval_cfg_path),
            "--output-dir",
            str(conf_eval_dir),
            "--device",
            "cpu",
        ]
    )
    assert (conf_eval_dir / "eval_summary.json").is_file()
    assert (conf_eval_dir / "resource_metrics.json").is_file()
    for fname in ("preds_clean.npz", "preds_indomain_snr_10db.npz"):
        npz = np.load(conf_eval_dir / fname)
        assert npz["logits"].dtype == np.float16
        assert np.all(np.isfinite(npz["logits"]))
    assert conf_res["latency_b1"]["batch_size"] == 1
    assert conf_res["latency_b256"]["batch_size"] == 256
    assert conf_res["memory"]["self_max_rss_mib"] > 0.0
    assert len(conf_res["conditions"]) == 2


def test_gmm_hmm_short_audio_and_training_validation_guards(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    word_wavs = {
        w: rng.normal(0.0, 0.05, size=(1, CLIP_SAMPLES)).astype(np.float32)
        for w in CLASSES_35
    }

    with pytest.raises(ValueError, match="silence_waveforms"):
        GMMHMMCWS(
            protocol="12class",
            word_states=2,
            silence_states=2,
            n_mix=1,
            n_iter=1,
            num_workers=1,
        ).fit(word_wavs, silence_waveforms=None)

    fitted = GMMHMMCWS(
        protocol="35class",
        word_states=2,
        silence_states=2,
        n_mix=1,
        n_iter=1,
        num_workers=1,
    ).fit(word_wavs)
    for short_len in (1, 160):
        short_logits = fitted.predict_logits(
            rng.normal(0.0, 0.05, size=(1, short_len)).astype(np.float32)
        )
        assert short_logits.shape == (1, 35)
        assert np.all(np.isfinite(short_logits))

    train_gmm_hmm = _load_script_module("train_gmm_hmm")
    with pytest.raises(ValueError, match="silence-clips"):
        train_gmm_hmm.main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "gmm_hmm.yaml"),
                "--protocol",
                "12class",
                "--silence-clips",
                "0",
                "--run-dir",
                str(tmp_path / "bad_gmm"),
            ]
        )

    train_conformer = _load_script_module("train_conformer")
    with pytest.raises(ValueError, match="epochs"):
        train_conformer.main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "mel_conformer.yaml"),
                "--override",
                "training.epochs=0",
                "--run-dir",
                str(tmp_path / "bad_conf"),
            ]
        )
