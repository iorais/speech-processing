"""Day-1 MPS hardware sanity benchmark with PYTORCH_ENABLE_MPS_FALLBACK=0."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table

from speech_kws.data.constants import CLIP_SAMPLES
from speech_kws.models import (
    ConformerActivationTap,
    ConformerKWS,
    LogMelFrontend,
    SincNetFrontend,
)

EXPECTED_TRAIN_BATCHES_PER_EPOCH = 331  # ~84,843 train clips / 256 batch size


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Day-1 MPS hardware benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/mps_benchmark.json")
    )
    return parser.parse_args()


def _build_model(frontend_name: str, device: torch.device) -> ConformerKWS:
    if frontend_name == "log_mel":
        frontend: nn.Module = LogMelFrontend()
    elif frontend_name == "sincnet":
        frontend = SincNetFrontend(init_mode="mel")
    else:
        raise ValueError(f"Unknown frontend: {frontend_name}")
    model = ConformerKWS(frontend=frontend, num_classes=35)
    return model.to(device)


def _time_train_step(
    model: ConformerKWS,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
    warmup: int,
    trials: int,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameter_groups(weight_decay=1e-2), lr=2e-3
    )
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(
        batch_size, CLIP_SAMPLES, device=device, dtype=torch.float32
    )
    y = torch.randint(0, 35, (batch_size,), device=device, dtype=torch.long)

    def _one_step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_fp16
        ):
            logits = model(x)
            loss = criterion(logits.float(), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite loss encountered during MPS benchmark step."
            )
        loss.backward()
        optimizer.step()
        return float(loss.detach().item())

    for _ in range(warmup):
        _one_step()
        torch.mps.synchronize()

    step_times_ms: list[float] = []
    for _ in range(trials):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        _one_step()
        torch.mps.synchronize()
        t1 = time.perf_counter()
        step_times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(step_times_ms, dtype=np.float64)
    median_ms = float(np.median(arr))
    epoch_sec = (median_ms / 1000.0) * EXPECTED_TRAIN_BATCHES_PER_EPOCH
    total_100_min = (epoch_sec * 100.0) / 60.0
    return {
        "median_step_ms": median_ms,
        "mean_step_ms": float(np.mean(arr)),
        "p95_step_ms": float(np.percentile(arr, 95)),
        "est_epoch_sec": float(epoch_sec),
        "est_100_epochs_min": float(total_100_min),
    }


def main() -> None:
    """Benchmark Mel-Conformer and SincNet-Conformer training speed on MPS."""
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    args = parse_args()
    console = Console()

    if not torch.backends.mps.is_available():
        console.print(
            "[bold red]MPS device is not available.[/bold red] "
            "Run outside sandbox on Apple Silicon for Metal GPU access."
        )
        sys.exit(1)

    device = torch.device("mps")
    mel_model = _build_model("log_mel", device)
    sinc_model = _build_model("sincnet", device)

    mel_backbone = mel_model.backbone_parameter_count()
    sinc_backbone = sinc_model.backbone_parameter_count()
    if mel_backbone != sinc_backbone:
        raise AssertionError(
            f"Backbone parity mismatch: {mel_backbone} vs {sinc_backbone}"
        )

    # Verify all 8 activation tap points and SincNet cutoff gradients under MPS
    probe_x = torch.randn(4, CLIP_SAMPLES, device=device, dtype=torch.float32)
    with ConformerActivationTap(sinc_model, detach_to_cpu=True) as tap:
        logits = sinc_model(probe_x)
        loss = logits.sum()
    loss.backward()

    expected_keys = [
        f"layer_{i}_{mod}" for i in range(4) for mod in ("mhsa", "conv")
    ]
    for key in expected_keys:
        if key not in tap.activations:
            raise AssertionError(f"Missing Conformer activation tap {key}")
        if tuple(tap.activations[key].shape) != (4, 101, 80):
            shape = tuple(tap.activations[key].shape)
            raise AssertionError(f"Unexpected tap shape for {key}: {shape}")

    assert isinstance(sinc_model.frontend, SincNetFrontend)
    for p in sinc_model.frontend.cutoff_parameters():
        if (
            p.grad is None
            or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().sum()) == 0.0
        ):
            raise AssertionError(
                "SincNet cutoff gradients failed sanity check on MPS."
            )

    # Benchmark Mel (FP32), SincNet (FP32), and SincNet (FP16 w/ FP32 cutoffs)
    mel_fp32 = _time_train_step(
        _build_model("log_mel", device),
        args.batch_size,
        device,
        False,
        args.warmup,
        args.trials,
    )
    sinc_fp32 = _time_train_step(
        _build_model("sincnet", device),
        args.batch_size,
        device,
        False,
        args.warmup,
        args.trials,
    )
    sinc_fp16 = _time_train_step(
        _build_model("sincnet", device),
        args.batch_size,
        device,
        True,
        args.warmup,
        args.trials,
    )

    rec = (
        "Use FP16 autocast (with FP32 cutoffs)"
        if sinc_fp32["est_epoch_sec"] > 60.0
        and sinc_fp16["est_epoch_sec"] < sinc_fp32["est_epoch_sec"]
        else "FP32 is comfortably fast (<60s/epoch)"
    )

    payload = {
        "torch_version": torch.__version__,
        "pytorch_enable_mps_fallback": os.environ.get(
            "PYTORCH_ENABLE_MPS_FALLBACK"
        ),
        "batch_size": args.batch_size,
        "backbone_params": mel_backbone,
        "sincnet_frontend_params": sinc_model.frontend_parameter_count(),
        "tap_keys_verified": expected_keys,
        "benchmarks": {
            "mel_conformer_fp32": mel_fp32,
            "sincnet_conformer_fp32": sinc_fp32,
            "sincnet_conformer_fp16": sinc_fp16,
        },
        "recommendation": rec,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    table = Table(
        title=(
            "Day-1 MPS Benchmark "
            f"(PYTORCH_ENABLE_MPS_FALLBACK=0, B={args.batch_size})"
        )
    )
    table.add_column("Configuration", style="bold")
    table.add_column("Median Step (ms)", justify="right")
    table.add_column("Est. Epoch (s)", justify="right")
    table.add_column("Est. 100 Epochs (min)", justify="right")
    for label, stats in (
        ("Mel-Conformer (FP32)", mel_fp32),
        ("SincNet-Conformer (FP32)", sinc_fp32),
        ("SincNet-Conformer (FP16 autocast)", sinc_fp16),
    ):
        table.add_row(
            label,
            f"{stats['median_step_ms']:.2f}",
            f"{stats['est_epoch_sec']:.1f}",
            f"{stats['est_100_epochs_min']:.1f}",
        )
    console.print(table)
    console.print(
        f"[green]Backbone param parity:[/green] {mel_backbone:,} params "
        f"(+{sinc_model.frontend_parameter_count()} SincNet cutoffs) | "
        f"[bold cyan]Recommendation:[/bold cyan] {rec}"
    )


if __name__ == "__main__":
    main()
