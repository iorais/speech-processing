"""Experiment 4 runner: Whisper-tiny frozen linear head & zero-shot ASR."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperModel,
    WhisperProcessor,
)

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES
from speech_kws.data.datasets import INT16_SCALE
from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.noise import (
    extract_noise_slice,
    load_noise_bank,
    mix_at_snr,
)
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.eval.metrics import benchmark_latency
from speech_kws.eval.runner import evaluate_snr_grid
from speech_kws.models.whisper_kws import (
    WhisperEncoderLinearHead,
    WhisperLinearHeadAdapter,
    evaluate_whisper_zero_shot,
    extract_whisper_active_embeddings,
)
from speech_kws.utils.config import load_config
from speech_kws.utils.repro import (
    create_run_dir,
    get_device,
    seed_everything,
    snapshot_run_metadata,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Experiment 4 Whisper-tiny evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/whisper_tiny.yaml"),
        help="Path to Whisper-tiny YAML config.",
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=Path("configs/eval_snr.yaml"),
        help="Path to unified SNR evaluation YAML config.",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "linear_head", "zero_shot"),
        default="all",
        help="Which Whisper-tiny mode(s) to run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device string ('auto', 'mps', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--zero-shot-max-clips",
        type=int,
        default=0,
        help="Optional cap on zero-shot test clips per condition (0 = all).",
    )
    parser.add_argument(
        "--zero-shot-conditions",
        nargs="+",
        default=[
            "clean",
            "indomain_snr_10db",
            "indomain_snr_0db",
            "ood_snr_0db",
        ],
        help="Conditions to run batched zero-shot ASR decoding on.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional explicit run directory.",
    )
    return parser.parse_args(argv)


def _get_or_extract_embeddings(
    split: str,
    waveforms_int16: np.ndarray,
    cache_dir: Path,
    processor: Any,
    encoder: nn.Module,
    device: torch.device,
    active_frames: int,
    batch_size: int = 64,
) -> np.ndarray:
    """Load cached 50-frame Whisper encoder embeddings or extract and save."""
    cache_path = cache_dir / f"whisper_tiny_f{active_frames}_{split}.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == waveforms_int16.shape[0]:
            return arr.astype(np.float32, copy=False)

    wavs_f32 = waveforms_int16.astype(np.float32) * INT16_SCALE
    embs = extract_whisper_active_embeddings(
        wavs_f32,
        processor=processor,
        encoder=encoder,
        device=device,
        active_frames=active_frames,
        batch_size=batch_size,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embs)
    return embs


def _train_linear_head(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_y: np.ndarray,
    hidden_size: int,
    active_frames: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> tuple[WhisperEncoderLinearHead, dict[str, Any]]:
    """Train the frozen-encoder linear classification head deterministically."""
    seed_everything(seed)
    head = WhisperEncoderLinearHead(
        hidden_size=hidden_size,
        num_classes=len(CLASSES_35),
        active_frames=active_frames,
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.from_numpy(train_emb), torch.from_numpy(train_y)
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=gen
    )

    val_x_dev = torch.from_numpy(val_emb).to(device)
    val_y_dev = torch.from_numpy(val_y).to(device)

    best_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        head.train()
        for xb, yb in train_loader:
            xb_dev = xb.to(device)
            yb_dev = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(xb_dev)
            loss = criterion(logits, yb_dev)
            loss.backward()
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(val_x_dev)
            val_preds = torch.argmax(val_logits, dim=1)
            val_acc = float((val_preds == val_y_dev).float().mean().item())
        if val_acc > best_acc or epoch == 1:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in head.state_dict().items()
            }

    head.load_state_dict(best_state)
    head.eval()
    return head, {
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_acc),
        "train_wall_sec": float(time.perf_counter() - t0),
        "head_params": int(sum(p.numel() for p in head.parameters())),
    }


def _build_noisy_test_waveforms(
    clean_wavs: np.ndarray,
    clip_indices: np.ndarray,
    condition: str,
    noise_schedule_df: pd.DataFrame,
    noise_bank: dict[str, np.ndarray],
) -> np.ndarray:
    """Mix test waveforms using the canonical deterministic noise schedule."""
    if condition == "clean":
        return clean_wavs
    parts = condition.split("_snr_")
    domain_key = parts[0]
    snr_str = parts[1].replace("db", "")
    snr_db = -float(snr_str[1:]) if snr_str.startswith("m") else float(snr_str)

    dom_df = noise_schedule_df[
        noise_schedule_df["domain"] == domain_key
    ].set_index("clip_idx")
    mixed = np.empty_like(clean_wavs, dtype=np.float32)
    for out_i, clip_idx in enumerate(clip_indices):
        row = dom_df.loc[int(clip_idx)]
        noise_slice = extract_noise_slice(
            noise_bank[str(row["noise_id"])],
            int(row["start_sample"]),
            CLIP_SAMPLES,
        )
        mixed[out_i] = mix_at_snr(clean_wavs[out_i], noise_slice, snr_db=snr_db)
    return mixed


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Execute Experiment 4 Whisper-tiny linear head and zero-shot eval."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    eval_cfg = load_config(args.eval_config)
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)
    device = get_device(args.device)

    if args.run_dir is not None:
        run_dir = args.run_dir
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(
            cfg["paths"]["runs_root"], cfg["experiment"]["name"], seed
        )
    snapshot_run_metadata(run_dir, cfg, repo_dir=REPO_ROOT)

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
    noise_schedule_df = pd.read_csv(manifests_dir / "eval_noise_schedule.csv")

    model_id = str(cfg["model"]["model_id"])
    active_frames = int(cfg["model"]["active_frames"])
    hidden_size = int(cfg["model"]["hidden_size"])
    processor = WhisperProcessor.from_pretrained(model_id)

    results: dict[str, Any] = {
        "model_id": model_id,
        "device": str(device),
        "run_dir": str(run_dir),
    }

    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    test_int16 = build_or_load_split_cache(
        manifest_df, split="test", gsc_dir=gsc_dir, cache_dir=cache_dir
    )

    if args.mode in ("all", "linear_head"):
        whisper_base = WhisperModel.from_pretrained(model_id)
        encoder = whisper_base.get_encoder().to(device).eval()

        train_df = manifest_df[manifest_df["split"] == "train"].reset_index(
            drop=True
        )
        val_df = manifest_df[manifest_df["split"] == "val"].reset_index(
            drop=True
        )
        train_int16 = build_or_load_split_cache(
            manifest_df, split="train", gsc_dir=gsc_dir, cache_dir=cache_dir
        )
        val_int16 = build_or_load_split_cache(
            manifest_df, split="val", gsc_dir=gsc_dir, cache_dir=cache_dir
        )

        t_ext = time.perf_counter()
        train_emb = _get_or_extract_embeddings(
            "train",
            train_int16,
            cache_dir,
            processor,
            encoder,
            device,
            active_frames,
        )
        val_emb = _get_or_extract_embeddings(
            "val",
            val_int16,
            cache_dir,
            processor,
            encoder,
            device,
            active_frames,
        )
        _ = _get_or_extract_embeddings(
            "test",
            test_int16,
            cache_dir,
            processor,
            encoder,
            device,
            active_frames,
        )
        extract_sec = time.perf_counter() - t_ext

        lh_cfg = cfg["model"]["linear_head"]
        head, lh_stats = _train_linear_head(
            train_emb=train_emb,
            train_y=train_df["label_35"].to_numpy(dtype=np.int64),
            val_emb=val_emb,
            val_y=val_df["label_35"].to_numpy(dtype=np.int64),
            hidden_size=hidden_size,
            active_frames=active_frames,
            epochs=int(lh_cfg["epochs"]),
            batch_size=int(lh_cfg["batch_size"]),
            lr=float(lh_cfg["lr"]),
            weight_decay=float(lh_cfg["weight_decay"]),
            device=device,
            seed=seed,
        )
        ckpt_path = run_dir / "checkpoints" / "best.pt"
        torch.save(
            {
                "head_state_dict": head.state_dict(),
                "config": cfg,
                "active_frames": active_frames,
                "hidden_size": hidden_size,
                "num_classes": len(CLASSES_35),
                "best_val_acc": lh_stats["best_val_acc"],
            },
            ckpt_path,
        )
        lh_stats["extract_wall_sec"] = float(extract_sec)
        with (run_dir / "linear_head_summary.json").open(
            "w", encoding="utf-8"
        ) as fh:
            json.dump(lh_stats, fh, indent=2)

        adapter = WhisperLinearHeadAdapter(
            processor=processor,
            encoder=encoder,
            head=head,
            device=device,
            protocol="35class",
            name="whisper_tiny_linear",
            batch_size=64,
        )
        test_clean_f32 = test_int16.astype(np.float32) * INT16_SCALE
        test_labels = test_df["label_35"].to_numpy(dtype=np.int64)
        eval_summary = evaluate_snr_grid(
            adapter=adapter,
            clean_waveforms=test_clean_f32,
            labels=test_labels,
            class_names=CLASSES_35,
            noise_schedule_df=noise_schedule_df,
            noise_bank=noise_bank,
            snr_levels=eval_cfg["eval"]["snr_levels_db"],
            batch_size=64,
            output_dir=run_dir / "eval",
        )
        sample_clip = test_clean_f32[:1]
        latency_b1 = benchmark_latency(
            lambda: adapter.predict_logits(sample_clip),
            warmup=3,
            trials=15,
            sync_mps=(device.type == "mps"),
        )
        eval_summary["latency_b1_ms"] = latency_b1
        with (run_dir / "eval" / "eval_summary.json").open(
            "w", encoding="utf-8"
        ) as fh:
            json.dump(eval_summary, fh, indent=2)
        results["linear_head"] = lh_stats
        results["linear_head_eval"] = eval_summary

    if args.mode in ("all", "zero_shot"):
        gen_model = WhisperForConditionalGeneration.from_pretrained(
            model_id
        ).to(device)
        gen_model.eval()
        zs_cfg = cfg["model"]["zero_shot"]

        n_test = len(test_df)
        if args.zero_shot_max_clips > 0 and args.zero_shot_max_clips < n_test:
            rng_sub = np.random.default_rng(seed)
            sub_idx = np.sort(
                rng_sub.choice(
                    n_test, size=args.zero_shot_max_clips, replace=False
                )
            )
        else:
            sub_idx = np.arange(n_test, dtype=np.int64)

        clean_wavs = test_int16[sub_idx].astype(np.float32) * INT16_SCALE
        targets = test_df.iloc[sub_idx]["label_35"].to_numpy(dtype=np.int64)

        zs_results: dict[str, Any] = {}
        for cond in args.zero_shot_conditions:
            cond_wavs = _build_noisy_test_waveforms(
                clean_wavs,
                sub_idx,
                cond,
                noise_schedule_df,
                noise_bank,
            )
            t_cond = time.perf_counter()
            out = evaluate_whisper_zero_shot(
                waveforms=cond_wavs,
                targets=targets,
                processor=processor,
                model=gen_model,
                device=device,
                language=str(zs_cfg["language"]),
                batch_size=int(zs_cfg["batch_size"]),
                classes=CLASSES_35,
            )
            wall = time.perf_counter() - t_cond
            zs_results[cond] = {
                "n_clips": out["n_clips"],
                "strict_acc": out["strict_acc"],
                "homophone_acc": out["homophone_acc"],
                "strict_oov_rate": out["strict_oov_rate"],
                "homophone_oov_rate": out["homophone_oov_rate"],
                "wall_sec": float(wall),
                "clips_per_sec": float(out["n_clips"] / max(1e-9, wall)),
            }

        with (run_dir / "zero_shot_summary.json").open(
            "w", encoding="utf-8"
        ) as fh:
            json.dump(zs_results, fh, indent=2)
        results["zero_shot"] = zs_results

        console = Console()
        table = Table(title="Whisper-tiny Zero-Shot Summary")
        table.add_column("Condition", style="bold")
        table.add_column("Strict Acc", justify="right")
        table.add_column("Homophone Acc", justify="right")
        table.add_column("OOV Rate", justify="right")
        for cond, row in zs_results.items():
            table.add_row(
                cond,
                f"{row['strict_acc'] * 100:.2f}%",
                f"{row['homophone_acc'] * 100:.2f}%",
                f"{row['homophone_oov_rate'] * 100:.2f}%",
            )
        console.print(table)

    return results


if __name__ == "__main__":
    main()
