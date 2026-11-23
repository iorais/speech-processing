"""Reproducibility, device selection, and immutable experiment run snapshots."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from speech_kws.utils.config import save_config


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch CPU, and Apple MPS RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    """Resolve PyTorch device ('auto' prefers MPS, then CUDA, then CPU)."""
    choice = preferred.lower().strip()
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if choice == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "Requested device='mps', but MPS is not available."
            )
        return torch.device("mps")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested device='cuda', but CUDA is not available."
            )
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preferred!r}")


def create_run_dir(runs_root: str | Path, exp_name: str, seed: int) -> Path:
    """Create timestamped run directory with checkpoints/ and eval/ subdirs."""
    root = Path(runs_root)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    safe_name = exp_name.strip().replace(" ", "_")
    run_dir = root / f"{safe_name}_s{seed}_{stamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{safe_name}_s{seed}_{stamp}_{suffix}"
        suffix += 1
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    (run_dir / "eval").mkdir(parents=True, exist_ok=False)
    return run_dir


def _try_git_info(repo_dir: Path) -> dict[str, Any]:
    """Try reading git SHA and dirty status; return Nones if unavailable."""
    info: dict[str, Any] = {"git_sha": None, "git_dirty": None}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        info["git_sha"] = sha
        info["git_dirty"] = bool(status)
    except Exception:
        pass
    return info


def snapshot_run_metadata(
    run_dir: str | Path,
    cfg: dict[str, Any],
    repo_dir: str | Path | None = None,
) -> None:
    """Persist resolved config.yaml and env_snapshot.json into run_dir."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    snapshot: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "torchaudio_version": torchaudio.__version__,
        "numpy_version": np.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "pytorch_enable_mps_fallback": os.environ.get(
            "PYTORCH_ENABLE_MPS_FALLBACK"
        ),
    }
    if repo_dir is not None:
        snapshot.update(_try_git_info(Path(repo_dir)))

    with (out_dir / "env_snapshot.json").open("w", encoding="utf-8") as fh:
        json.dump(snapshot, fh, indent=2)
