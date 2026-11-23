"""In-memory int16 waveform RAM cache built directly via soundfile."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from speech_kws.data.constants import CLIP_SAMPLES, SAMPLE_RATE


def load_wav_int16_fixed(
    path: str | Path, target_len: int = CLIP_SAMPLES
) -> np.ndarray:
    """Read 16 kHz mono WAV as int16 and pad/truncate to target_len."""
    data, sr = sf.read(path, dtype="int16", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz WAV at {path}, got {sr} Hz."
        )
    if data.ndim > 1:
        data = data[:, 0]

    n = len(data)
    if n == target_len:
        return np.ascontiguousarray(data, dtype=np.int16)
    out = np.zeros(target_len, dtype=np.int16)
    copy_len = min(n, target_len)
    out[:copy_len] = data[:copy_len]
    return out


def _manifest_signature(rel_paths: list[str]) -> str:
    """Compute a deterministic SHA256 digest over ordered relative paths."""
    hasher = hashlib.sha256()
    hasher.update(f"{len(rel_paths)}\n".encode())
    for rel in rel_paths:
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def build_or_load_split_cache(
    manifest_df: pd.DataFrame,
    split: str,
    gsc_dir: str | Path,
    cache_dir: str | Path,
    force: bool = False,
) -> np.ndarray:
    """Build or load contiguous (N, 16000) int16 RAM cache for a split."""
    split_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
    rel_paths = split_df["rel_path"].tolist()
    signature = _manifest_signature(rel_paths)

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / f"{split}_int16.npy"
    meta_path = out_dir / f"{split}_meta.json"

    if not force and npy_path.is_file() and meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("signature") == signature and meta.get("num_clips") == len(
            rel_paths
        ):
            return np.load(npy_path, mmap_mode=None)

    gsc_root = Path(gsc_dir)
    arr = np.zeros((len(rel_paths), CLIP_SAMPLES), dtype=np.int16)
    for idx, rel in enumerate(
        tqdm(
            rel_paths,
            desc=f"Caching {split} int16",
            unit="clip",
            mininterval=0.5,
        )
    ):
        arr[idx] = load_wav_int16_fixed(gsc_root / rel, target_len=CLIP_SAMPLES)

    tmp_npy = out_dir / f"{split}_int16.tmp.npy"
    np.save(tmp_npy, arr)
    tmp_npy.replace(npy_path)

    meta = {
        "split": split,
        "num_clips": len(rel_paths),
        "clip_samples": CLIP_SAMPLES,
        "dtype": "int16",
        "signature": signature,
        "bytes": int(arr.nbytes),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return arr
