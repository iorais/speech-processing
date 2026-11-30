"""Unit and Streamlit AppTest tests for the Live 4-Model On-Device Demo."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.demo.four_model_engine import (
    MODEL_DISPLAY_NAMES,
    FourModelEngine,
    center_crop_on_peak,
    render_heatmap_rgb,
)
from speech_kws.demo.predictors import (
    ConformerKWSPredictor,
    DeterministicCommandPredictor,
    MockFrontend,
    synthesize_command_waveform,
)
from speech_kws.models import LogMelFrontend, SincNetFrontend

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SlowWhisperStub(DeterministicCommandPredictor):
    """Stub verifying async thread execution does not inflate sync time."""

    def predict(self, audio_or_cmd, *, sample_rate=SAMPLE_RATE):
        time.sleep(0.08)
        return super().predict(audio_or_cmd, sample_rate=sample_rate)


def test_center_crop_on_peak_aligns_long_and_short_clips() -> None:
    """Peak aligner crops around active speech burst and pads short clips."""
    long_wav = np.zeros(CLIP_SAMPLES * 3, dtype=np.float32)
    burst_start = int(CLIP_SAMPLES * 1.4)
    long_wav[burst_start : burst_start + 4000] = 0.6
    cropped = center_crop_on_peak(long_wav, sample_rate=SAMPLE_RATE)
    assert cropped.shape == (CLIP_SAMPLES,)
    assert float(np.max(np.abs(cropped))) == pytest.approx(0.6, abs=1e-5)

    short_wav = np.ones(4000, dtype=np.float32) * 0.2
    padded = center_crop_on_peak(short_wav, sample_rate=SAMPLE_RATE)
    assert padded.shape == (CLIP_SAMPLES,)


def test_four_model_engine_sync_async_and_sorted_heatmaps() -> None:
    """Engine runs Models 1-3 sync, Whisper async, and sorts SincNet bins."""
    mel_pred = ConformerKWSPredictor.from_frontend(
        LogMelFrontend(),
        num_classes=len(CLASSES_35),
        class_names=CLASSES_35,
        name=MODEL_DISPLAY_NAMES["mel_conformer"],
        device="cpu",
    )
    sinc_pred = ConformerKWSPredictor.from_frontend(
        SincNetFrontend(init_mode="mel", kernel_size=51),
        num_classes=len(CLASSES_35),
        class_names=CLASSES_35,
        name=MODEL_DISPLAY_NAMES["sincnet_mel"],
        device="cpu",
    )
    gmm_pred = DeterministicCommandPredictor(
        default_command="tree",
        confidence=0.81,
        name=MODEL_DISPLAY_NAMES["gmm_hmm"],
        frontend=MockFrontend(),
        class_names=CLASSES_35,
    )
    whisper_pred = _SlowWhisperStub(
        default_command="tree",
        confidence=0.96,
        name=MODEL_DISPLAY_NAMES["whisper_tiny"],
        class_names=CLASSES_35,
    )

    engine = FourModelEngine(
        predictors={
            "gmm_hmm": gmm_pred,
            "mel_conformer": mel_pred,
            "sincnet_mel": sinc_pred,
            "whisper_tiny": whisper_pred,
        },
        device_labels={
            "gmm_hmm": "cpu",
            "mel_conformer": "cpu",
            "sincnet_mel": "cpu",
            "whisper_tiny": "cpu",
        },
    )
    try:
        warmup_ms = engine.warmup()
        assert set(warmup_ms.keys()) == {
            "gmm_hmm",
            "mel_conformer",
            "sincnet_mel",
            "whisper_tiny",
        }
        wav = synthesize_command_waveform("tree", sample_rate=SAMPLE_RATE)
        res = engine.infer(wav, sample_rate=SAMPLE_RATE, vad_threshold=0.005)
        assert res.vad_active is True
        assert set(res.results.keys()) == {
            "gmm_hmm",
            "mel_conformer",
            "sincnet_mel",
            "whisper_tiny",
        }
        assert res.whisper_ms is not None and res.whisper_ms >= 70.0
        assert res.mel_heatmap is not None
        assert res.mel_heatmap.shape == (80, 101)
        assert res.sincnet_heatmap is not None
        assert res.sincnet_heatmap.shape == (80, 101)
        assert res.sincnet_centers_hz is not None
        assert np.all(np.diff(res.sincnet_centers_hz) >= 0.0)

        rgb = render_heatmap_rgb(
            res.sincnet_heatmap,
            centers_hz=res.sincnet_centers_hz,
            mark_4khz=True,
        )
        assert rgb.shape == (80, 101, 3)
        assert rgb.dtype == np.uint8
    finally:
        engine.close()


def test_live_4model_streamlit_app_renders_with_mock_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamlit AppTest renders all 3 tabs and Replay+SNR controls cleanly."""
    monkeypatch.setenv("SPEECH_KWS_DEMO_MOCK", "1")
    app_path = REPO_ROOT / "apps" / "live_4model_demo.py"
    at = AppTest.from_file(str(app_path), default_timeout=20.0)
    at.run()
    assert not at.exception, f"AppTest raised exception: {at.exception}"
    assert len(at.tabs) == 3
    assert len(at.metric) >= 8
    # Trigger Replay Audio button inside Voice-Controlled Snake tab
    replay_btns = [b for b in at.button if b.key == "snake_run_replay"]
    assert len(replay_btns) == 1
    replay_btns[0].click().run()
    assert not at.exception
    os.environ.pop("SPEECH_KWS_DEMO_MOCK", None)
