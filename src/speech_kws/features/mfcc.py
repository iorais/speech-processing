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
    # Guard delta width for short sequences (width=9 matches 101 frames)
    width = min(
        9,
        mfcc_static.shape[1]
        if mfcc_static.shape[1] % 2 == 1
        else mfcc_static.shape[1] - 1,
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
