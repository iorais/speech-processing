"""Unit and synthetic smoke tests for Exp 2 SincNet-Conformer training."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import soundfile as sf

from speech_kws.data.constants import CLASSES_12, CLASSES_35, CLIP_SAMPLES
from speech_kws.data.manifests import LABEL_TO_IDX_12, LABEL_TO_IDX_35
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_train_conformer() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "train_conformer.py"
    spec = importlib.util.spec_from_file_location(
        "_test_train_conformer_exp2", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_synthetic_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create a minimal speaker-disjoint dataset and RAM cache for smoke."""
    data_root = tmp_path / "data"
    gsc_dir = data_root / "raw" / "gsc"
    noise_dir = data_root / "raw" / "noise"
    manifests_dir = data_root / "manifests"
    cache_dir = data_root / "cache"
    runs_root = tmp_path / "runs"

    for directory in (noise_dir, manifests_dir, cache_dir, runs_root):
        directory.mkdir(parents=True, exist_ok=True)

    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / 16000.0
    rows: list[dict[str, object]] = []
    for split, spk_prefix in (("train", "spkT"), ("val", "spkV")):
        for word_idx, word in enumerate(CLASSES_35):
            word_dir = gsc_dir / word
            word_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{spk_prefix}{word_idx:02d}_nohash_0.wav"
            freq = 280.0 + 20.0 * float(word_idx)
            wav = 0.25 * np.sin(2.0 * np.pi * freq * t)
            wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
            sf.write(word_dir / fname, wav_i16, 16000, subtype="PCM_16")
            lbl12_name = word if word in CLASSES_12[:10] else "unknown"
            rows.append(
                {
                    "rel_path": f"{word}/{fname}",
                    "split": split,
                    "word": word,
                    "label_35": LABEL_TO_IDX_35[word],
                    "label_12_name": lbl12_name,
                    "label_12": LABEL_TO_IDX_12[lbl12_name],
                    "speaker_id": f"{spk_prefix}{word_idx:02d}",
                    "utterance_idx": 0,
                    "num_samples": CLIP_SAMPLES,
                    "sample_rate": 16000,
                    "duration_sec": 1.0,
                }
            )

    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(manifests_dir / "gsc_v2_manifest.csv", index=False)
    for split in ("train", "val"):
        build_or_load_split_cache(
            manifest_df, split=split, gsc_dir=gsc_dir, cache_dir=cache_dir
        )

    rng = np.random.default_rng(7)
    train_noise = (0.04 * rng.standard_normal(CLIP_SAMPLES * 2)).astype(
        np.float32
    )
    train_noise_path = noise_dir / "train_white.wav"
    sf.write(train_noise_path, train_noise, 16000, subtype="FLOAT")

    noise_manifest = {
        "sample_rate": 16000,
        "entries": [
            {
                "noise_id": "train_white",
                "partition": "train",
                "domain": "gsc_train",
                "path": str(train_noise_path.relative_to(data_root)),
                "num_samples": int(len(train_noise)),
            }
        ],
    }
    with (manifests_dir / "noise_manifest.json").open(
        "w", encoding="utf-8"
    ) as fh:
        json.dump(noise_manifest, fh, indent=2)

    return {
        "data_root": data_root,
        "gsc_dir": gsc_dir,
        "manifests_dir": manifests_dir,
        "cache_dir": cache_dir,
        "runs_root": runs_root,
    }


def test_sincnet_configs_match_mel_spec_augment_and_enable_amp() -> None:
    """Both Mel-init and Linear-init SincNet configs match Mel SpecAugment."""
    mel_cfg = load_config(REPO_ROOT / "configs" / "mel_conformer.yaml")
    sinc_mel = load_config(REPO_ROOT / "configs" / "sincnet_conformer_mel.yaml")
    sinc_lin = load_config(
        REPO_ROOT / "configs" / "sincnet_conformer_linear.yaml"
    )

    assert sinc_mel["model"]["frontend"] == "sincnet"
    assert sinc_mel["model"]["amp"] is True
    assert sinc_mel["model"]["sincnet"]["init_mode"] == "mel"
    assert sinc_mel["model"]["sincnet"]["cutoff_weight_decay"] == 0.0
    assert sinc_mel["spec_augment"] == mel_cfg["spec_augment"]

    assert sinc_lin["model"]["frontend"] == "sincnet"
    assert sinc_lin["model"]["amp"] is True
    assert sinc_lin["model"]["sincnet"]["init_mode"] == "linear"
    assert sinc_lin["spec_augment"] == mel_cfg["spec_augment"]


def test_sincnet_training_logs_cutoff_grads_and_jsd_artifacts(
    tmp_path: Path,
) -> None:
    """Smoke-test SincNet training telemetry, JSD logging, and checkpoint."""
    ws = _build_synthetic_workspace(tmp_path)
    train_mod = _load_train_conformer()
    run_dir = ws["runs_root"] / "sincnet_smoke"

    summary = train_mod.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "sincnet_conformer_mel.yaml"),
            "--run-dir",
            str(run_dir),
            "--override",
            "experiment.device=cpu",
            "training.epochs=2",
            "training.batch_size=16",
            "training.warmup_epochs=1",
            "conformer.num_layers=1",
            "conformer.ffn_dim=32",
            "model.sincnet.kernel_size=51",
            f"paths.data_root={ws['data_root']}",
            f"paths.gsc_dir={ws['gsc_dir']}",
            f"paths.manifests_dir={ws['manifests_dir']}",
            f"paths.cache_dir={ws['cache_dir']}",
            f"paths.runs_root={ws['runs_root']}",
        ]
    )

    assert summary["frontend"] == "sincnet"
    assert summary["frontend_params"] == 160
    assert summary["sincnet_init_mode"] == "mel"
    assert np.isfinite(summary["sincnet_best_jsd_mean"])
    assert summary["sincnet_best_jsd_mean"] >= 0.0

    metrics_rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(metrics_rows) == 2
    for row in metrics_rows:
        assert "sincnet_cutoff_grad_norm" in row
        assert np.isfinite(row["sincnet_cutoff_grad_norm"])
        assert row["sincnet_cutoff_grad_norm"] > 0.0
        assert np.isfinite(row["sincnet_jsd_mean"])
        assert row["sincnet_jsd_mean"] >= 0.0

    filters_path = run_dir / "sincnet_filters.json"
    assert filters_path.exists()
    filters_data = json.loads(filters_path.read_text(encoding="utf-8"))
    assert filters_data["init_mode"] == "mel"
    assert filters_data["n_filters"] == 80
    for snap_key in ("init", "best", "final"):
        f1 = np.asarray(filters_data[snap_key]["f1_hz"], dtype=np.float64)
        f2 = np.asarray(filters_data[snap_key]["f2_hz"], dtype=np.float64)
        assert f1.shape == (80,)
        assert f2.shape == (80,)
        assert np.all(f2 - f1 >= 50.0 - 1e-3)

    adapter = train_mod.ConformerKWSAdapter.from_checkpoint(
        run_dir / "checkpoints" / "best.pt", device="cpu"
    )
    dummy = np.zeros((2, CLIP_SAMPLES), dtype=np.float32)
    logits = adapter.predict_logits(dummy)
    assert logits.shape == (2, len(CLASSES_35))
    assert np.all(np.isfinite(logits))
