"""Unit tests for 101-frame alignment and finite outputs across features."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from speech_kws.data import CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.features import (
    extract_log_mel,
    extract_lpcc,
    extract_mfcc_39,
    extract_plp,
)
from speech_kws.models import LogMelFrontend, SincNetFrontend


def _synthetic_speech_signal() -> np.ndarray:
    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(42)
    voiced = 0.4 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(
        2.0 * np.pi * 1200.0 * t
    )
    fricative = 0.05 * rng.normal(0.0, 1.0, size=CLIP_SAMPLES)
    return (voiced + fricative).astype(np.float32)


def test_centered_101_frame_shapes_and_finiteness() -> None:
    wav = _synthetic_speech_signal()

    log_mel = extract_log_mel(wav)
    mfcc_39 = extract_mfcc_39(wav, cmvn=True)
    lpcc_16 = extract_lpcc(wav, order=16)
    plp_13 = extract_plp(wav, order=12, n_ceps=13)

    assert log_mel.shape == (101, 80)
    assert mfcc_39.shape == (101, 39)
    assert lpcc_16.shape == (101, 16)
    assert plp_13.shape == (101, 13)

    for arr in (log_mel, mfcc_39, lpcc_16, plp_13):
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))

    # CMVN check on MFCC
    assert np.allclose(mfcc_39.mean(axis=0), 0.0, atol=1e-4)

    # PyTorch front-ends match 101-frame parity
    wav_t = torch.from_numpy(wav).unsqueeze(0)
    mel_fe = LogMelFrontend()
    sinc_fe = SincNetFrontend()
    assert tuple(mel_fe(wav_t).shape) == (1, 101, 80)
    assert tuple(sinc_fe(wav_t).shape) == (1, 101, 80)


def test_silent_waveform_edge_case_is_finite() -> None:
    silence = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    for arr in (
        extract_log_mel(silence),
        extract_mfcc_39(silence, cmvn=True),
        extract_lpcc(silence, order=16),
        extract_plp(silence, order=12, n_ceps=13),
    ):
        assert arr.shape[0] == 101
        assert np.all(np.isfinite(arr))


def test_extract_mfcc_39_empty_and_short_waveforms() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        extract_mfcc_39(np.zeros(0, dtype=np.float32))

    rng = np.random.default_rng(7)
    for length, expected_frames in ((1, 1), (160, 2), (320, 3)):
        wav = rng.normal(0.0, 0.2, size=length).astype(np.float32)
        feats = extract_mfcc_39(wav, cmvn=True)
        assert feats.shape == (expected_frames, 39)
        assert feats.dtype == np.float32
        assert np.all(np.isfinite(feats))
