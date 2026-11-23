"""Centered 101-frame 80-bin Log-Mel spectrogram extractor."""

from __future__ import annotations

import librosa
import numpy as np

from speech_kws.data.constants import SAMPLE_RATE


def extract_log_mel(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    f_min: float = 50.0,
    f_max: float = 8000.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute centered Log-Mel spectrogram of shape (101, 80) in float32."""
    wav = np.asarray(waveform, dtype=np.float32)
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        window="hann",
        center=True,
        pad_mode="reflect",
        power=2.0,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        htk=True,
        norm=None,
    )
    log_mel = np.log(np.maximum(mel, 0.0) + eps)
    return np.ascontiguousarray(log_mel.T, dtype=np.float32)
