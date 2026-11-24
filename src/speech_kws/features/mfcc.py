"""Centered 39-dimensional MFCC (+ Delta + Delta-Delta + CMVN) extractor."""

from __future__ import annotations

import librosa
import numpy as np

from speech_kws.data.constants import SAMPLE_RATE


def extract_mfcc_39(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    n_mfcc: int = 13,
    n_mels: int = 40,
    f_min: float = 50.0,
    f_max: float = 8000.0,
    cmvn: bool = True,
) -> np.ndarray:
    """Compute 39-dim MFCC (static + delta + delta-delta), shape (101, 39)."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        raise ValueError("Input waveform must be non-empty.")
    mfcc_static = librosa.feature.mfcc(
        y=wav,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        center=True,
        pad_mode="reflect",
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
    )
    n_frames = mfcc_static.shape[1]
    if n_frames < 3:
        delta1 = librosa.feature.delta(
            mfcc_static, width=3, order=1, mode="nearest"
        )
        delta2 = librosa.feature.delta(
            mfcc_static, width=3, order=2, mode="nearest"
        )
    else:
        # Guard delta width for short sequences (width=9 matches 101 frames)
        width = min(
            9,
            n_frames if n_frames % 2 == 1 else n_frames - 1,
        )
        width = max(3, width)
        delta1 = librosa.feature.delta(mfcc_static, width=width, order=1)
        delta2 = librosa.feature.delta(mfcc_static, width=width, order=2)

    feats = np.vstack([mfcc_static, delta1, delta2]).T.astype(np.float32)
    if cmvn:
        mean = feats.mean(axis=0, keepdims=True)
        std = feats.std(axis=0, keepdims=True)
        feats = (feats - mean) / (std + 1e-6)
    return np.ascontiguousarray(feats, dtype=np.float32)
