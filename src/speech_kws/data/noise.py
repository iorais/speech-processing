"""Deterministic SNR mixing, noise slicing, and time-shift utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from speech_kws.data.constants import CLIP_SAMPLES, SAMPLE_RATE


def load_noise_bank(
    noise_manifest: dict[str, Any], data_root: str | Path
) -> dict[str, np.ndarray]:
    """Load all cataloged noise recordings as float32 16 kHz mono arrays."""
    root = Path(data_root)
    bank: dict[str, np.ndarray] = {}
    for entry in noise_manifest["entries"]:
        rel_or_abs = Path(entry["path"])
        wav_path = (
            rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)
        )
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(
                f"Noise file {wav_path} has sr={sr}, expected {SAMPLE_RATE}."
            )
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        bank[entry["noise_id"]] = np.asarray(audio, dtype=np.float32)
    return bank


def extract_noise_slice(
    noise_audio: np.ndarray,
    start_sample: int,
    length: int = CLIP_SAMPLES,
) -> np.ndarray:
    """Extract a fixed-length noise slice with circular wrap-around."""
    total = len(noise_audio)
    if total == 0:
        raise ValueError("Cannot extract slice from empty noise array.")
    idx = (np.arange(length, dtype=np.int64) + int(start_sample)) % total
    return np.asarray(noise_audio[idx], dtype=np.float32)


def mix_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    eps: float = 1e-10,
) -> np.ndarray:
    """Mix clean speech and noise at an exact target SNR (dB)."""
    clean_f = np.asarray(clean, dtype=np.float32)
    noise_f = np.asarray(noise, dtype=np.float32)
    if clean_f.shape != noise_f.shape:
        raise ValueError(
            f"Shape mismatch: clean {clean_f.shape} vs noise {noise_f.shape}"
        )

    p_signal = float(np.mean(np.square(clean_f, dtype=np.float64)))
    p_noise = float(np.mean(np.square(noise_f, dtype=np.float64)))
    if p_signal < eps or p_noise < eps:
        return clean_f.copy()

    target_ratio = 10.0 ** (float(snr_db) / 10.0)
    scale = np.sqrt(p_signal / (p_noise * target_ratio))
    mixed = clean_f + np.float32(scale) * noise_f
    return np.asarray(mixed, dtype=np.float32)


def random_time_shift(
    wav: np.ndarray,
    max_shift_samples: int = 1600,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shift waveform randomly up to max_shift_samples with zero padding."""
    if max_shift_samples <= 0:
        return np.asarray(wav, dtype=np.float32).copy()
    generator = rng if rng is not None else np.random.default_rng()
    shift = int(generator.integers(-max_shift_samples, max_shift_samples + 1))
    if shift == 0:
        return np.asarray(wav, dtype=np.float32).copy()

    out = np.zeros_like(wav, dtype=np.float32)
    if shift > 0:
        out[shift:] = wav[:-shift]
    else:
        out[:shift] = wav[-shift:]
    return out
