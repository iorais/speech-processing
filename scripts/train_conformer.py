"""Train Conformer KWS models (Log-Mel or SincNet) with SpecAugment2D."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader

from speech_kws.data.constants import CLASSES_12, CLASSES_35
from speech_kws.data.datasets import Balanced12ClassSampler, GSCWaveformDataset
from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.noise import load_noise_bank
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.eval.jsd import filterbank_jsd
from speech_kws.models import ConformerKWS, LogMelFrontend, SincNetFrontend
from speech_kws.models.spec_augment import build_spec_augment_from_config
from speech_kws.utils.config import load_config
from speech_kws.utils.repro import (
    create_run_dir,
    get_device,
    seed_everything,
    snapshot_run_metadata,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Conformer training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mel_conformer.yaml"),
        help="Path to YAML training config.",
    )
    parser.add_argument(
        "--override",
        action="extend",
        nargs="+",
        default=[],
        help="Dotted config overrides (e.g. training.epochs=2).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker count (defaults to config or 0).",
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep DataLoader workers alive across epochs when num_workers>0.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional explicit run output directory.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max gradient L2 norm for clipping.",
    )
    return parser.parse_args(argv)


class WorkerInitFn:
    """Picklable DataLoader worker_init_fn re-seeding dataset RNG per epoch."""

    def __init__(
        self, base_seed: int, epoch_counter: Any | None = None
    ) -> None:
        self.base_seed = int(base_seed)
        self.epoch_counter = epoch_counter

    def __call__(self, worker_id: int) -> None:
        """Seed worker RNG streams deterministically per epoch and worker."""
        info = torch.utils.data.get_worker_info()
        if info is None:
            return
        epoch = (
            int(self.epoch_counter.value)
            if self.epoch_counter is not None
            else 0
        )
        # PyTorch worker info.seed is signed int64 and can be negative.
        worker_seed = int(info.seed) & 0xFFFFFFFFFFFFFFFF
        seq = np.random.SeedSequence(
            [
                self.base_seed & 0xFFFFFFFFFFFFFFFF,
                epoch,
                int(worker_id),
                worker_seed,
            ]
        )
        if hasattr(info.dataset, "rng"):
            info.dataset.rng = np.random.default_rng(seq)
        py_seed = int(seq.generate_state(1, dtype=np.uint32)[0])
        random.seed(py_seed)
        np.random.seed(py_seed)


def build_conformer_from_config(
    cfg: dict[str, Any], num_classes: int | None = None
) -> ConformerKWS:
    """Build ``ConformerKWS`` with ``log_mel`` or ``sincnet`` front-end.

    Args:
        cfg: Resolved YAML configuration dictionary.
        num_classes: Optional explicit class count override.

    Returns:
        Instantiated ``ConformerKWS`` model.
    """
    protocol = str(cfg.get("training", {}).get("protocol", "35class"))
    if num_classes is None:
        num_classes = (
            len(CLASSES_35) if protocol == "35class" else len(CLASSES_12)
        )

    audio_cfg = cfg["audio"]
    conf_cfg = cfg["conformer"]
    model_cfg = cfg["model"]
    frontend_type = str(model_cfg.get("frontend", "log_mel")).lower().strip()
    input_dim = int(conf_cfg["input_dim"])

    if frontend_type == "log_mel":
        frontend: nn.Module = LogMelFrontend(
            sample_rate=int(audio_cfg["sample_rate"]),
            n_fft=int(audio_cfg["n_fft"]),
            win_length=int(audio_cfg["win_length"]),
            hop_length=int(audio_cfg["hop_length"]),
            n_mels=input_dim,
            f_min=float(audio_cfg["f_min"]),
            f_max=float(audio_cfg["f_max"]),
        )
    elif frontend_type == "sincnet":
        sinc_cfg = model_cfg.get("sincnet", {})
        frontend = SincNetFrontend(
            n_filters=input_dim,
            kernel_size=int(sinc_cfg.get("kernel_size", 401)),
            sample_rate=int(audio_cfg["sample_rate"]),
            f_min=float(audio_cfg["f_min"]),
            f_max=min(
                float(audio_cfg["f_max"]),
                float(sinc_cfg.get("f_max", 7950.0)),
            ),
            min_bw=float(sinc_cfg.get("min_bw", 50.0)),
            pool_kernel=int(audio_cfg["win_length"]),
            hop_length=int(audio_cfg["hop_length"]),
            init_mode=str(sinc_cfg.get("init_mode", "mel")),
        )
    else:
        raise ValueError(
            f"Unsupported frontend {frontend_type!r}; "
            "expected 'log_mel' or 'sincnet'."
        )

    return ConformerKWS(
        frontend=frontend,
        num_classes=int(num_classes),
        input_dim=input_dim,
        num_heads=int(conf_cfg["num_heads"]),
        ffn_dim=int(conf_cfg["ffn_dim"]),
        num_layers=int(conf_cfg["num_layers"]),
        depthwise_conv_kernel_size=int(conf_cfg["depthwise_conv_kernel_size"]),
        dropout=float(conf_cfg["dropout"]),
        use_group_norm=bool(conf_cfg["use_group_norm"]),
        pooling=str(conf_cfg["pooling"]),
    )


class ConformerKWSAdapter:
    """KWSModelAdapter wrapper around a trained ``ConformerKWS`` checkpoint."""

    def __init__(
        self,
        model: ConformerKWS,
        device: torch.device,
        protocol: str = "35class",
        name: str = "mel_conformer",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.protocol = protocol
        self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        train_config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
        device: torch.device | str = "auto",
        name: str | None = None,
    ) -> ConformerKWSAdapter:
        """Load a ``ConformerKWSAdapter`` safely using ``weights_only=True``.

        Args:
            checkpoint_path: Path to ``best.pt`` or ``last.pt``.
            train_config_path: Optional YAML config overriding checkpoint cfg.
            config: Optional resolved config dictionary override.
            device: Target device string or ``torch.device``.
            name: Optional model adapter name override.

        Returns:
            Initialized ``ConformerKWSAdapter`` in eval mode.
        """
        ckpt = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        if config is not None:
            cfg = config
        elif train_config_path is not None:
            cfg = load_config(train_config_path)
        else:
            cfg = ckpt["config"]

        protocol = str(ckpt.get("protocol") or cfg["training"]["protocol"])
        num_classes = ckpt.get("num_classes")
        model = build_conformer_from_config(cfg, num_classes=num_classes)
        model.load_state_dict(ckpt["model_state_dict"])

        resolved_device = (
            device if isinstance(device, torch.device) else get_device(device)
        )
        model_name = name or str(
            ckpt.get("model_name")
            or cfg.get("experiment", {}).get("name", "mel_conformer")
        )
        return cls(
            model=model,
            device=resolved_device,
            protocol=protocol,
            name=model_name,
        )

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        """Predict float32 logits for ``(B, 16000)`` waveforms."""
        arr = np.asarray(waveforms, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected 1D or 2D waveforms array, got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return np.empty((0, self.model.num_classes), dtype=np.float32)

        tensor = torch.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32)
        ).to(self.device)
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(tensor, spec_augment=None)
        return np.ascontiguousarray(
            logits.detach().cpu().numpy(), dtype=np.float32
        )


def _resolve_git_info_sandbox_safe(repo_dir: Path) -> dict[str, Any]:
    """Probe system and CLT git binaries so SHA resolves inside sandbox."""
    for git_bin in (
        "git",
        "/Library/Developer/CommandLineTools/usr/bin/git",
        "/opt/homebrew/bin/git",
        "/usr/local/bin/git",
    ):
        try:
            sha = subprocess.check_output(
                [git_bin, "rev-parse", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            status = subprocess.check_output(
                [git_bin, "status", "--porcelain"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            return {"git_sha": sha, "git_dirty": bool(status)}
        except Exception:
            continue
    return {"git_sha": None, "git_dirty": None}


def _patch_env_snapshot_git(run_dir: Path, repo_dir: Path) -> dict[str, Any]:
    """Ensure env_snapshot.json contains git metadata when resolvable."""
    snap_path = run_dir / "env_snapshot.json"
    with snap_path.open("r", encoding="utf-8") as fh:
        snap = json.load(fh)
    if snap.get("git_sha") is None:
        resolved = _resolve_git_info_sandbox_safe(repo_dir)
        if resolved.get("git_sha") is not None:
            snap.update(resolved)
            with snap_path.open("w", encoding="utf-8") as fh:
                json.dump(snap, fh, indent=2)
    return snap


def _host_max_rss_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return raw / divisor


def _sincnet_cutoff_grad_norm(frontend: SincNetFrontend) -> float:
    """Compute unclipped L2 gradient norm across SincNet cutoff parameters."""
    sq_sum = 0.0
    for param in frontend.cutoff_parameters():
        if param.grad is not None:
            grad_norm = float(param.grad.detach().float().norm(2).item())
            sq_sum += grad_norm * grad_norm
    return float(sq_sum**0.5)


def _sincnet_cutoff_snapshot(
    frontend: SincNetFrontend,
) -> dict[str, list[float]]:
    """Return sorted-index bandpass cutoffs, centers, and bandwidths in Hz."""
    with torch.no_grad():
        f1_t, f2_t = frontend.get_cutoffs_hz()
        f1 = f1_t.detach().cpu().numpy().astype(np.float64)
        f2 = f2_t.detach().cpu().numpy().astype(np.float64)
    centers = 0.5 * (f1 + f2)
    bandwidths = f2 - f1
    return {
        "f1_hz": [float(v) for v in f1],
        "f2_hz": [float(v) for v in f2],
        "center_hz": [float(v) for v in centers],
        "bandwidth_hz": [float(v) for v in bandwidths],
    }


def _serialize_jsd_summary(jsd_res: dict[str, Any]) -> dict[str, Any]:
    """Convert ``filterbank_jsd`` output into JSON-serializable primitives."""
    return {
        "mean_jsd": float(jsd_res["mean_jsd"]),
        "median_jsd": float(jsd_res["median_jsd"]),
        "max_jsd": float(jsd_res["max_jsd"]),
        "per_filter_jsd": [float(v) for v in jsd_res["per_filter_jsd"]],
    }


def _mps_memory_mib(device: torch.device) -> dict[str, float | None]:
    if (
        device.type != "mps"
        or not torch.backends.mps.is_available()
        or not hasattr(torch, "mps")
    ):
        return {
            "current_allocated_mib": None,
            "driver_allocated_mib": None,
            "recommended_max_mib": None,
        }
    torch.mps.synchronize()
    scale = 1024.0 * 1024.0
    return {
        "current_allocated_mib": float(
            torch.mps.current_allocated_memory() / scale
        ),
        "driver_allocated_mib": float(
            torch.mps.driver_allocated_memory() / scale
        ),
        "recommended_max_mib": float(
            torch.mps.recommended_max_memory() / scale
        ),
    }


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LRScheduler:
    if epochs <= 1:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    eff_warmup = min(max(0, warmup_epochs), max(0, epochs - 1))
    if eff_warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1.0e-6
        )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0e-3, end_factor=1.0, total_iters=eff_warmup
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - eff_warmup, eta_min=1.0e-6
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[eff_warmup]
    )


def _evaluate_loader(
    model: ConformerKWS,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for waveforms, targets in loader:
            wav_dev = waveforms.to(device)
            tgt_dev = targets.to(device)
            logits = model(wav_dev, spec_augment=None)
            loss = criterion(logits.float(), tgt_dev)
            bs = int(tgt_dev.size(0))
            total_loss += float(loss.item()) * bs
            preds = torch.argmax(logits, dim=1)
            total_correct += int((preds == tgt_dev).sum().item())
            total_items += bs
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    val_sec = time.perf_counter() - t0
    avg_loss = total_loss / max(1, total_items)
    acc = total_correct / max(1, total_items)
    return avg_loss, acc, val_sec


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run Conformer training, validation, and checkpoint/resource logging."""
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.override)
    epochs = int(cfg["training"]["epochs"])
    if epochs < 1:
        raise ValueError(f"training.epochs must be >= 1, got {epochs}.")
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)

    device = get_device(str(cfg["experiment"].get("device", "auto")))

    if args.run_dir is not None:
        run_dir = args.run_dir
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(
            cfg["paths"]["runs_root"], cfg["experiment"]["name"], seed
        )

    snapshot_run_metadata(run_dir, cfg, repo_dir=REPO_ROOT)
    env_snap = _patch_env_snapshot_git(run_dir, REPO_ROOT)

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
    train_noise_ids = tuple(
        str(e["noise_id"])
        for e in noise_manifest["entries"]
        if e.get("partition") == "train"
    )

    train_cfg = cfg["training"]
    protocol = str(train_cfg["protocol"])
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    lr = float(train_cfg["lr"])
    warmup_epochs = int(train_cfg["warmup_epochs"])
    weight_decay = float(train_cfg["weight_decay"])

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(
        drop=True
    )
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
    train_int16 = build_or_load_split_cache(
        manifest_df, split="train", gsc_dir=gsc_dir, cache_dir=cache_dir
    )
    val_int16 = build_or_load_split_cache(
        manifest_df, split="val", gsc_dir=gsc_dir, cache_dir=cache_dir
    )

    silence_prob = (
        float(train_cfg.get("silence_prob", 0.10))
        if protocol == "12class"
        else 0.0
    )
    train_ds = GSCWaveformDataset(
        manifest_df=train_df,
        protocol=protocol,
        waveforms_int16=train_int16,
        gsc_dir=gsc_dir,
        augment=True,
        max_shift_samples=int(train_cfg.get("max_shift_samples", 1600)),
        noise_bank=noise_bank,
        noise_ids=train_noise_ids,
        noise_prob=float(train_cfg.get("noise_prob", 0.8)),
        snr_range_db=(
            float(train_cfg.get("snr_min_db", 0.0)),
            float(train_cfg.get("snr_max_db", 20.0)),
        ),
        silence_prob=silence_prob,
        seed=seed,
    )
    val_ds = GSCWaveformDataset(
        manifest_df=val_df,
        protocol=protocol,
        waveforms_int16=val_int16,
        gsc_dir=gsc_dir,
        augment=False,
        seed=seed,
    )

    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(train_cfg.get("num_workers", 0))
    )
    use_persistent = (
        bool(args.persistent_workers)
        if args.persistent_workers is not None
        else (num_workers > 0)
    )
    if num_workers <= 0:
        use_persistent = False

    epoch_counter = (
        mp.Value("i", 0) if (num_workers > 0 and not use_persistent) else None
    )
    worker_init = (
        WorkerInitFn(base_seed=seed, epoch_counter=epoch_counter)
        if num_workers > 0
        else None
    )
    loader_gen = torch.Generator().manual_seed(seed)

    sampler = (
        Balanced12ClassSampler(train_ds.labels, seed=seed)
        if protocol == "12class"
        else None
    )
    train_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=use_persistent,
        worker_init_fn=worker_init,
        generator=loader_gen,
    )
    val_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = build_conformer_from_config(cfg).to(device)
    spec_augment = build_spec_augment_from_config(cfg)
    if spec_augment is not None:
        spec_augment = spec_augment.to(device)

    use_amp = bool(cfg["model"].get("amp", False)) and device.type in (
        "mps",
        "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameter_groups(weight_decay=weight_decay), lr=lr
    )
    scheduler = _build_lr_scheduler(
        optimizer, epochs=epochs, warmup_epochs=warmup_epochs
    )
    criterion = nn.CrossEntropyLoss()

    metrics_path = run_dir / "metrics.jsonl"
    best_ckpt_path = run_dir / "checkpoints" / "best.pt"
    last_ckpt_path = run_dir / "checkpoints" / "last.pt"

    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    sincnet_frontend = (
        model.frontend if isinstance(model.frontend, SincNetFrontend) else None
    )
    sinc_init_cutoffs: dict[str, list[float]] | None = None
    sinc_init_responses: np.ndarray | None = None
    best_sinc_cutoffs: dict[str, list[float]] | None = None
    best_sinc_jsd: dict[str, Any] | None = None
    final_sinc_cutoffs: dict[str, list[float]] | None = None
    final_sinc_jsd: dict[str, Any] | None = None
    if sincnet_frontend is not None:
        sinc_init_cutoffs = _sincnet_cutoff_snapshot(sincnet_frontend)
        sinc_init_responses = sincnet_frontend.frequency_responses()

    total_train_wall_start = time.perf_counter()

    with metrics_path.open("w", encoding="utf-8") as metrics_fh:
        for epoch in range(1, epochs + 1):
            if epoch_counter is not None:
                epoch_counter.value = epoch - 1

            model.train()
            if spec_augment is not None:
                spec_augment.train()

            epoch_start = time.perf_counter()
            data_sec = 0.0
            compute_sec = 0.0
            total_loss = 0.0
            total_correct = 0
            total_items = 0
            steps = 0
            cutoff_grad_sum = 0.0

            data_wait_start = time.perf_counter()
            for waveforms, targets in train_loader:
                data_sec += time.perf_counter() - data_wait_start

                comp_start = time.perf_counter()
                wav_dev = waveforms.to(device)
                tgt_dev = targets.to(device)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits = model(wav_dev, spec_augment=spec_augment)
                    loss = criterion(logits.float(), tgt_dev)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss encountered at epoch {epoch}."
                    )

                loss.backward()
                if sincnet_frontend is not None:
                    cutoff_grad_sum += _sincnet_cutoff_grad_norm(
                        sincnet_frontend
                    )
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(args.grad_clip)
                )
                optimizer.step()

                if device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.synchronize()
                compute_sec += time.perf_counter() - comp_start

                bs = int(tgt_dev.size(0))
                total_loss += float(loss.detach().item()) * bs
                preds = torch.argmax(logits.detach(), dim=1)
                total_correct += int((preds == tgt_dev).sum().item())
                total_items += bs
                steps += 1

                data_wait_start = time.perf_counter()

            scheduler.step()
            train_loss = total_loss / max(1, total_items)
            train_acc = total_correct / max(1, total_items)

            val_loss, val_acc, val_sec = _evaluate_loader(
                model, val_loader, criterion, device
            )
            epoch_sec = time.perf_counter() - epoch_start
            train_sec = data_sec + compute_sec
            ms_per_step = (compute_sec / max(1, steps)) * 1000.0
            clips_per_sec = total_items / max(1e-9, train_sec)
            mps_mem = _mps_memory_mib(device)
            rss_mib = _host_max_rss_mib()
            current_lr = float(optimizer.param_groups[0]["lr"])

            is_best = val_acc > best_val_acc or epoch == 1
            if is_best:
                best_val_acc = float(val_acc)
                best_epoch = int(epoch)

            sinc_row_extra: dict[str, float] = {}
            if sincnet_frontend is not None and sinc_init_responses is not None:
                epoch_jsd = _serialize_jsd_summary(
                    filterbank_jsd(
                        sinc_init_responses,
                        sincnet_frontend.frequency_responses(),
                    )
                )
                epoch_cutoffs = _sincnet_cutoff_snapshot(sincnet_frontend)
                final_sinc_cutoffs = epoch_cutoffs
                final_sinc_jsd = epoch_jsd
                if is_best:
                    best_sinc_cutoffs = epoch_cutoffs
                    best_sinc_jsd = epoch_jsd
                sinc_row_extra = {
                    "sincnet_cutoff_grad_norm": float(
                        cutoff_grad_sum / max(1, steps)
                    ),
                    "sincnet_jsd_mean": float(epoch_jsd["mean_jsd"]),
                    "sincnet_jsd_median": float(epoch_jsd["median_jsd"]),
                    "sincnet_jsd_max": float(epoch_jsd["max_jsd"]),
                }

            ckpt_payload: dict[str, Any] = {
                "epoch": int(epoch),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": float(best_val_acc),
                "val_acc": float(val_acc),
                "val_loss": float(val_loss),
                "protocol": protocol,
                "num_classes": int(model.num_classes),
                "model_name": str(cfg["experiment"]["name"]),
                "config": cfg,
            }
            torch.save(ckpt_payload, last_ckpt_path)
            if is_best:
                torch.save(ckpt_payload, best_ckpt_path)

            row: dict[str, Any] = {
                "epoch": int(epoch),
                "lr": current_lr,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "epoch_sec": float(epoch_sec),
                "data_sec": float(data_sec),
                "compute_sec": float(compute_sec),
                "val_sec": float(val_sec),
                "ms_per_step": float(ms_per_step),
                "clips_per_sec": float(clips_per_sec),
                "rss_self_mib": float(rss_mib),
                "mps_current_allocated_mib": mps_mem["current_allocated_mib"],
                "mps_driver_allocated_mib": mps_mem["driver_allocated_mib"],
                "mps_recommended_max_mib": mps_mem["recommended_max_mib"],
                **sinc_row_extra,
            }
            history.append(row)
            metrics_fh.write(json.dumps(row) + "\n")
            metrics_fh.flush()

    total_wall_sec = time.perf_counter() - total_train_wall_start
    final_mps_mem = _mps_memory_mib(device)
    final_rss_mib = _host_max_rss_mib()

    median_epoch_sec = float(np.median([r["epoch_sec"] for r in history]))
    median_ms_per_step = float(np.median([r["ms_per_step"] for r in history]))
    median_clips_per_sec = float(
        np.median([r["clips_per_sec"] for r in history])
    )

    sinc_summary_extra: dict[str, Any] = {}
    if (
        sincnet_frontend is not None
        and sinc_init_cutoffs is not None
        and best_sinc_cutoffs is not None
        and best_sinc_jsd is not None
        and final_sinc_cutoffs is not None
        and final_sinc_jsd is not None
    ):
        filters_path = run_dir / "sincnet_filters.json"
        filters_payload: dict[str, Any] = {
            "init_mode": str(sincnet_frontend.init_mode),
            "n_filters": int(sincnet_frontend.n_filters),
            "kernel_size": int(sincnet_frontend.kernel_size),
            "sample_rate": int(sincnet_frontend.sample_rate),
            "f_min": float(sincnet_frontend.f_min),
            "f_max": float(sincnet_frontend.f_max),
            "min_bw": float(sincnet_frontend.min_bw),
            "best_epoch": int(best_epoch),
            "init": sinc_init_cutoffs,
            "best": best_sinc_cutoffs,
            "final": final_sinc_cutoffs,
            "best_jsd": best_sinc_jsd,
            "final_jsd": final_sinc_jsd,
        }
        with filters_path.open("w", encoding="utf-8") as fh:
            json.dump(filters_payload, fh, indent=2)
        sinc_summary_extra = {
            "sincnet_init_mode": str(sincnet_frontend.init_mode),
            "sincnet_best_jsd_mean": float(best_sinc_jsd["mean_jsd"]),
            "sincnet_best_jsd_median": float(best_sinc_jsd["median_jsd"]),
            "sincnet_final_jsd_mean": float(final_sinc_jsd["mean_jsd"]),
            "sincnet_filters_path": str(filters_path),
        }

    summary: dict[str, Any] = {
        "experiment": str(cfg["experiment"]["name"]),
        "model_type": "conformer",
        "frontend": str(cfg["model"].get("frontend", "log_mel")),
        "protocol": protocol,
        "device": str(device),
        "seed": seed,
        "git_sha": env_snap.get("git_sha"),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_val_acc": float(history[-1]["val_acc"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "backbone_params": int(model.backbone_parameter_count()),
        "frontend_params": int(model.frontend_parameter_count()),
        "total_wall_sec": float(total_wall_sec),
        "median_epoch_sec": median_epoch_sec,
        "median_ms_per_step": median_ms_per_step,
        "median_clips_per_sec": median_clips_per_sec,
        "best_checkpoint_path": str(best_ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
        "run_dir": str(run_dir),
        **sinc_summary_extra,
    }
    with (run_dir / "train_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    resource_metrics: dict[str, Any] = {
        "device": str(device),
        "num_workers": num_workers,
        "persistent_workers": use_persistent,
        "batch_size": batch_size,
        "amp": use_amp,
        "total_wall_sec": float(total_wall_sec),
        "median_epoch_sec": median_epoch_sec,
        "median_data_sec": float(np.median([r["data_sec"] for r in history])),
        "median_compute_sec": float(
            np.median([r["compute_sec"] for r in history])
        ),
        "median_ms_per_step": median_ms_per_step,
        "median_clips_per_sec": median_clips_per_sec,
        "rss_self_mib": final_rss_mib,
        "mps_memory_mib": final_mps_mem,
        "best_checkpoint_size_bytes": int(best_ckpt_path.stat().st_size),
    }
    with (run_dir / "resource_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(resource_metrics, fh, indent=2)

    console = Console()
    table = Table(title="Conformer Training Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Run Dir", str(run_dir))
    table.add_row("Device", str(device))
    table.add_row("Best Epoch", f"{best_epoch}/{epochs}")
    table.add_row("Best Val Acc", f"{best_val_acc * 100.0:.2f}%")
    table.add_row("Median Epoch (s)", f"{median_epoch_sec:.2f}")
    table.add_row("Median Step (ms)", f"{median_ms_per_step:.2f}")
    table.add_row("Median Train (clips/s)", f"{median_clips_per_sec:.1f}")
    table.add_row("Host Self RSS (MiB)", f"{final_rss_mib:.1f}")
    console.print(table)

    return summary


if __name__ == "__main__":
    main()
