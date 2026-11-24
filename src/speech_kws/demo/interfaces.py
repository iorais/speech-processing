"""Dependency-injection contracts and audio utilities for Voice Snake."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import librosa
import numpy as np
import soundfile as sf

from speech_kws.data.constants import CLIP_SAMPLES, SAMPLE_RATE

SNAKE_COMMANDS: tuple[str, ...] = (
    "up",
    "down",
    "left",
    "right",
    "stop",
    "go",
)


@dataclass(frozen=True)
class CommandPrediction:
    """Structured prediction returned by any injected CommandPredictor."""

    command: str | None
    raw_label: str | None
    confidence: float
    probs: dict[str, float]
    latency_ms: float
    frontend_features: np.ndarray | None
    model_name: str
    frontend_name: str
    reason: str = "accepted"


@runtime_checkable
class AcousticFrontend(Protocol):
    """Protocol for swappable acoustic front-end feature extractors."""

    name: str
    sample_rate: int

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """Extract (T, D) float32 acoustic features from a 1D waveform."""
        ...


@runtime_checkable
class FeatureClassifier(Protocol):
    """Protocol for downstream classifiers operating on (T, D) features."""

    name: str
    class_names: Sequence[str]

    def predict_logits_from_features(self, features: np.ndarray) -> np.ndarray:
        """Return class logits from (T, D) or (B, T, D) features."""
        ...


@runtime_checkable
class CommandPredictor(Protocol):
    """Protocol for end-to-end command predictors driving Voice Snake."""

    name: str
    frontend_name: str
    class_names: Sequence[str]

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Predict a Snake command from raw audio or simulated command text."""
        ...


def _to_float_mono(
    waveform: Any,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """Convert Tensor/array-like PCM or float audio to finite 1D mono."""
    if hasattr(waveform, "detach") and hasattr(waveform, "cpu"):
        arr = waveform.detach().cpu().numpy()
    else:
        arr = np.asarray(waveform)

    if arr.dtype == np.int16:
        arr_f = arr.astype(dtype) / 32768.0
    elif arr.dtype == np.int32:
        arr_f = arr.astype(dtype) / 2147483648.0
    elif arr.dtype == np.uint8:
        arr_f = (arr.astype(dtype) - 128.0) / 128.0
    else:
        arr_f = arr.astype(dtype, copy=False)

    if arr_f.ndim == 0 or arr_f.ndim > 2:
        raise ValueError(
            f"Expected 1D or 2D waveform array, got shape {arr_f.shape}."
        )
    if arr_f.size == 0:
        return np.zeros(0, dtype=dtype)
    arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0)
    if arr_f.ndim == 2:
        if arr_f.shape[0] == 1 or arr_f.shape[1] == 1:
            arr_f = arr_f.reshape(-1)
        elif arr_f.shape[0] <= 8 and arr_f.shape[0] < arr_f.shape[1]:
            arr_f = arr_f.mean(axis=0, dtype=dtype)
        else:
            arr_f = arr_f.mean(axis=1, dtype=dtype)

    return np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def _to_float32_mono(waveform: Any) -> np.ndarray:
    """Convert Tensor/array-like PCM or float audio to finite 1D float32."""
    return _to_float_mono(waveform, dtype=np.float32)


def normalize_waveform(
    waveform: np.ndarray | Sequence[float] | Any,
    target_len: int = CLIP_SAMPLES,
    *,
    sample_rate: int = SAMPLE_RATE,
    target_sample_rate: int = SAMPLE_RATE,
    crop: Literal["head", "tail"] = "head",
) -> np.ndarray:
    """Normalize arbitrary audio to a contiguous (target_len,) float32 array.

    Args:
        waveform: Input audio array, tensor, or sequence.
        target_len: Desired fixed output length in samples.
        sample_rate: Sampling rate of the input waveform in Hz.
        target_sample_rate: Output sampling rate in Hz.
        crop: Whether to keep the leading ('head') or trailing ('tail') window
            if the resampled audio exceeds ``target_len``.

    Returns:
        Contiguous 1D ``np.float32`` waveform of shape ``(target_len,)``.

    Raises:
        ValueError: If input dimensionality, sample rate, or crop mode is
            invalid.
    """
    if target_len < 1:
        raise ValueError(f"target_len must be >= 1, got {target_len}.")
    if sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be strictly positive.")
    if crop not in ("head", "tail"):
        raise ValueError(f"Unsupported crop mode {crop!r}; use head or tail.")

    mono = _to_float32_mono(waveform)
    if mono.size == 0:
        return np.zeros(target_len, dtype=np.float32)

    if sample_rate != target_sample_rate:
        mono = librosa.resample(
            mono.astype(np.float32, copy=False),
            orig_sr=sample_rate,
            target_sr=target_sample_rate,
        )
        mono = np.nan_to_num(
            np.asarray(mono, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    n = len(mono)
    if n == target_len:
        return np.ascontiguousarray(mono, dtype=np.float32)
    if n < target_len:
        out = np.zeros(target_len, dtype=np.float32)
        out[:n] = mono
        return out

    sliced = mono[:target_len] if crop == "head" else mono[-target_len:]
    return np.ascontiguousarray(sliced, dtype=np.float32)


def compute_rms(waveform: np.ndarray) -> float:
    """Compute root-mean-square amplitude safely for any array."""
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))


def softmax_probs(
    logits: np.ndarray,
    class_names: Sequence[str],
) -> tuple[str | None, float, dict[str, float]]:
    """Compute numerically stable softmax probabilities over class logits.

    Args:
        logits: 1D array of class logits matching ``class_names``.
        class_names: Sequence of class labels aligned with ``logits``.

    Returns:
        Tuple of ``(top_label, top_probability, label_to_prob_dict)``.

    Raises:
        ValueError: If logits are empty or do not match ``class_names``.
    """
    vec = np.asarray(logits, dtype=np.float64).reshape(-1)
    if vec.size == 0 or vec.size != len(class_names):
        raise ValueError(
            f"Logits length {vec.size} != class count {len(class_names)}."
        )
    vec = np.nan_to_num(vec, nan=-1e9, posinf=1e6, neginf=-1e9)
    shifted = vec - np.max(vec)
    exp_v = np.exp(np.clip(shifted, -80.0, 0.0))
    total = float(np.sum(exp_v))
    if total <= 0.0 or not np.isfinite(total):
        probs_arr = np.full(len(class_names), 1.0 / len(class_names))
    else:
        probs_arr = exp_v / total

    top_idx = int(np.argmax(probs_arr))
    probs = {
        label: float(prob)
        for label, prob in zip(class_names, probs_arr, strict=True)
    }
    return str(class_names[top_idx]), float(probs_arr[top_idx]), probs


def decode_wav_bytes(
    wav_bytes: bytes,
    *,
    target_len: int = CLIP_SAMPLES,
    target_sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Decode WAV bytes into a normalized 1D float32 waveform."""
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    return normalize_waveform(
        audio,
        target_len=target_len,
        sample_rate=int(sr),
        target_sample_rate=target_sample_rate,
    )


def encode_wav_bytes(
    waveform: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    normalize_peak: bool = False,
) -> bytes:
    """Encode waveform to PCM-16 WAV bytes for warning-free audio playback."""
    mono = _to_float32_mono(waveform)
    if mono.size == 0:
        mono = np.zeros(max(1, sample_rate // 10), dtype=np.float32)

    peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
    if normalize_peak and peak > 1.0:
        mono = mono / peak
    else:
        mono = np.clip(mono, -1.0, 1.0)

    buf = io.BytesIO()
    sf.write(buf, mono, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
