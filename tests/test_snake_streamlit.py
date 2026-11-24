"""AppTest integration tests for apps/snake_app.py across all input modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from speech_kws.data.constants import CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.demo import (
    SNAKE_COMMANDS,
    CommandPrediction,
    MockFrontend,
    encode_wav_bytes,
    synthesize_command_waveform,
)

APP_PATH = Path(__file__).resolve().parents[1] / "apps" / "snake_app.py"


def _run_injected_snake_app(
    frontend_registry,
    model_factories,
    data_root,
    runs_root,
):
    """Entrypoint executed inside AppTest.from_function for DI injection."""
    import sys
    from pathlib import Path

    repo_root = str(Path.cwd())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from apps.snake_app import render_snake_app

    render_snake_app(
        frontend_registry=frontend_registry,
        model_factories=model_factories,
        data_root=Path(data_root),
        runs_root=Path(runs_root),
        configure_page=True,
    )


def _find_button(at: AppTest, key: str) -> Any:
    return at.button(key=key)


def _find_selectbox(at: AppTest, key: str) -> Any:
    return at.selectbox(key=key)


def test_snake_app_boot_and_graceful_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_data = tmp_path / "no_data"
    empty_runs = tmp_path / "no_runs"
    empty_data.mkdir()
    empty_runs.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_data))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_runs))

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.html) >= 1
    assert "grid-template-columns" in at.html[0].value
    captions = " ".join(c.value for c in at.caption)
    assert "Active DI:" in captions


def test_snake_app_simulated_controls_and_quick_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Start with Go, then turn Up, then OOV Tree, then Stop, then Reset
    at = _find_button(at, "btn_cmd_go").click().run()
    assert not at.exception
    assert any(m.value == "Running" for m in at.metric)

    at = _find_button(at, "btn_cmd_up").click().run()
    assert not at.exception

    at = _find_button(at, "btn_cmd_tree").click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # Quick keyboard command input ("d" -> right)
    at = at.text_input(key="quick_cmd_input").input("d").run()
    at = _find_button(at, "btn_send_quick_cmd").click().run()
    assert not at.exception

    at = _find_button(at, "btn_cmd_stop").click().run()
    assert any(m.value == "Paused" for m in at.metric)

    at = _find_button(at, "reset_game").click().run()
    assert not at.exception
    assert any(m.value == "Paused" for m in at.metric)


def test_snake_app_di_frontend_and_model_swapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    at = (
        _find_selectbox(at, "frontend_select")
        .select("SincNet (Mel-init)")
        .run()
    )
    assert not at.exception
    assert "SincNet (Mel-init)" in " ".join(c.value for c in at.caption)

    at = _find_selectbox(at, "frontend_select").select("MFCC-39 (+D+DD)").run()
    assert not at.exception
    assert "MFCC-39 (+D+DD)" in " ".join(c.value for c in at.caption)

    at = (
        _find_selectbox(at, "model_select")
        .select("ConformerKWS Demo (Untrained Fallback)")
        .run()
    )
    assert not at.exception
    assert "ConformerKWS" in " ".join(c.value for c in at.caption)


def test_snake_app_clip_replay_snr_oov_and_wav_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = at.slider(key="cooldown_ms").set_value(0).run()
    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    assert not at.exception

    # Built-in synthesized "up" at 15 dB SNR should be accepted
    at = _find_selectbox(at, "clip_word").select("up").run()
    at = at.slider(key="clip_snr_db").set_value(15).run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert any(m.value == "Running" for m in at.metric)
    assert len(at.get("audio")) >= 1
    assert len(at.get("image")) >= 1

    # Built-in synthesized "tree" must be rejected as non_command
    at = _find_selectbox(at, "clip_word").select("tree").run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    df_last = at.dataframe[-1].value
    assert df_last.iloc[0]["raw_label"] == "tree"
    assert bool(df_last.iloc[0]["accepted"]) is False

    # Upload WAV file for "right"
    at = _find_selectbox(at, "clip_source").select("Upload WAV").run()
    wav_bytes = encode_wav_bytes(synthesize_command_waveform("right"))
    at = (
        at.file_uploader(key="wav_upload")
        .upload("right.wav", wav_bytes, "audio/wav")
        .run()
    )
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    df_up = at.dataframe[-1].value
    assert df_up.iloc[0]["command"] == "right"
    assert bool(df_up.iloc[0]["accepted"]) is True


def test_snake_app_live_mic_audio_input_and_silence_vad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = at.slider(key="cooldown_ms").set_value(0).run()
    at = at.radio(key="input_mode").set_value("Live Microphone").run()
    assert not at.exception
    assert any("sounddevice" in box.value for box in at.info)

    # Simulate browser mic recording of "up"
    up_bytes = encode_wav_bytes(synthesize_command_waveform("up"))
    at = (
        at.audio_input(key="mic_audio_input")
        .upload("up.wav", up_bytes, "audio/wav")
        .run()
    )
    assert not at.exception
    assert len(at.get("audio")) >= 1
    df_mic = at.dataframe[-1].value
    assert df_mic.iloc[0]["command"] == "up"
    assert bool(df_mic.iloc[0]["accepted"]) is True

    # Simulate silent recording -> VAD rejects as silence without warnings
    silent_bytes = encode_wav_bytes(np.zeros(CLIP_SAMPLES, dtype=np.float32))
    at = (
        at.audio_input(key="mic_audio_input")
        .upload("silence.wav", silent_bytes, "audio/wav")
        .run()
    )
    assert not at.exception
    df_sil = at.dataframe[-1].value
    assert df_sil.iloc[0]["reason"] == "silence"
    assert bool(df_sil.iloc[0]["accepted"]) is False


def test_snake_app_custom_di_registry_injection(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    class _InjectedPredictor:
        name = "Injected Custom Model"
        frontend_name = "Injected FrontEnd"
        class_names = SNAKE_COMMANDS

        def __init__(self, frontend: Any) -> None:
            self.frontend = frontend
            self.frontend_name = frontend.name

        def predict(
            self,
            audio_or_cmd: np.ndarray | str,
            *,
            sample_rate: int = SAMPLE_RATE,
        ) -> CommandPrediction:
            feats = (
                None
                if isinstance(audio_or_cmd, str)
                else self.frontend.extract(audio_or_cmd)
            )
            return CommandPrediction(
                command="down",
                raw_label="down",
                confidence=0.97,
                probs={
                    c: 0.97 if c == "down" else 0.006 for c in SNAKE_COMMANDS
                },
                latency_ms=0.2,
                frontend_features=feats,
                model_name=self.name,
                frontend_name=self.frontend_name,
            )

    build_calls: list[str] = []

    def _build_injected(fe: Any) -> _InjectedPredictor:
        build_calls.append(fe.name)
        return _InjectedPredictor(fe)

    fe_reg = {"Injected Mock FE": MockFrontend(name="Injected Mock FE")}
    model_factories = {"Injected Custom Model": _build_injected}

    at = AppTest.from_function(
        _run_injected_snake_app,
        kwargs={
            "frontend_registry": fe_reg,
            "model_factories": model_factories,
            "data_root": str(empty_dir),
            "runs_root": str(empty_dir),
        },
        default_timeout=15,
    ).run()
    assert not at.exception
    assert len(build_calls) == 1
    assert "Injected Custom Model" in " ".join(c.value for c in at.caption)
    assert "Injected Mock FE" in " ".join(c.value for c in at.caption)

    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    df_inj = at.dataframe[-1].value
    assert df_inj.iloc[0]["command"] == "down"
    assert df_inj.iloc[0]["model"] == "Injected Custom Model"


def test_snake_app_cli_args_heatmap_and_gsc_replay() -> None:
    from apps.snake_app import parse_app_cli_args, render_feature_heatmap_rgb

    from speech_kws.demo import resolve_data_root

    d_root, r_root = parse_app_cli_args(
        ["--data-root", "/tmp/d", "--runs-root", "/tmp/r", "--unknown-flag"]
    )
    assert d_root == Path("/tmp/d")
    assert r_root == Path("/tmp/r")

    rgb = render_feature_heatmap_rgb(np.ones((101, 80), dtype=np.float32))
    assert rgb.shape == (160, 404, 3)
    assert rgb.dtype == np.uint8

    empty_rgb = render_feature_heatmap_rgb(np.zeros((0, 0), dtype=np.float32))
    assert empty_rgb.shape == (160, 404, 3)

    resolved_data = resolve_data_root()
    if (
        resolved_data is not None
        and (resolved_data / "manifests" / "gsc_v2_manifest.csv").is_file()
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
        assert "GSC v2 Test Clips" in _find_selectbox(at, "clip_source").options
        at = _find_button(at, "run_clip_btn").click().run()
        assert not at.exception
        assert len(at.dataframe) >= 1


def test_snake_app_malformed_and_empty_audio_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    # 1. Malformed & empty WAV upload via file_uploader
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    at = _find_selectbox(at, "clip_source").select("Upload WAV").run()
    for fname, payload in [
        ("bad.wav", b"NOT_A_VALID_WAV_HEADER_12345"),
        ("empty.wav", b""),
    ]:
        at = (
            at.file_uploader(key="wav_upload")
            .upload(fname, payload, "audio/wav")
            .run()
        )
        assert not at.exception
        assert any("Could not decode audio:" in err.value for err in at.error)

    # 2. Malformed & empty WAV via live microphone audio_input
    at_mic = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at_mic = at_mic.slider(key="cooldown_ms").set_value(0).run()
    at_mic = at_mic.radio(key="input_mode").set_value("Live Microphone").run()
    for fname, payload in [
        ("bad_mic.wav", b"NOT_A_VALID_WAV_HEADER_12345"),
        ("empty_mic.wav", b""),
    ]:
        at_mic = (
            at_mic.audio_input(key="mic_audio_input")
            .upload(fname, payload, "audio/wav")
            .run()
        )
        assert not at_mic.exception
        assert any(
            "Could not decode audio:" in err.value for err in at_mic.error
        )
        assert len(at_mic.get("audio")) == 0

    # Rerun while broken mic recording persists must remain crash-free,
    # and subsequent valid audio must clear the error and drive the game.
    at_mic = at_mic.run()
    assert not at_mic.exception
    up_bytes = encode_wav_bytes(synthesize_command_waveform("up"))
    at_mic = (
        at_mic.audio_input(key="mic_audio_input")
        .upload("up.wav", up_bytes, "audio/wav")
        .run()
    )
    assert not at_mic.exception
    assert not at_mic.error
    assert at_mic.dataframe[-1].value.iloc[0]["command"] == "up"


def test_snake_app_corrupt_checkpoint_fallback_and_nan_heatmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings

    from apps.snake_app import render_feature_heatmap_rgb

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        nan_rgb = render_feature_heatmap_rgb(
            np.full((101, 80), np.nan, dtype=np.float32)
        )
    assert nan_rgb.shape == (160, 404, 3)
    assert nan_rgb.dtype == np.uint8

    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    bad_ckpt = tmp_path / "runs" / "bad_run" / "checkpoints" / "best.pt"
    bad_ckpt.parent.mkdir(parents=True)
    bad_ckpt.write_bytes(b"CORRUPT_BYTES")

    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_data))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(tmp_path / "runs"))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    ckpt_opt = next(
        opt
        for opt in _find_selectbox(at, "model_select").options
        if "bad_run/best.pt" in opt
    )
    at = _find_selectbox(at, "model_select").select(ckpt_opt).run()
    assert not at.exception
    assert any("Failed to load model" in err.value for err in at.error)

    # Fallback predictor continues to run inference cleanly
    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_snake_app_clip_replay_always_exposes_wav_uploader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = at.slider(key="cooldown_ms").set_value(0).run()
    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    assert not at.exception
    assert len(at.file_uploader) == 1

    # Uploading a WAV works even without switching clip_source to "Upload WAV"
    wav_left = encode_wav_bytes(synthesize_command_waveform("left"))
    at = (
        at.file_uploader(key="wav_upload")
        .upload("left.wav", wav_left, "audio/wav")
        .run()
    )
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert at.dataframe[-1].value.iloc[0]["command"] == "left"

    # Switching clip_word resets preference back to synthesized clip
    at = _find_selectbox(at, "clip_word").select("tree").run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert at.dataframe[-1].value.iloc[0]["raw_label"] == "tree"


def test_snake_app_reupload_same_wav_after_source_switch_uses_uploaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_dir))
    monkeypatch.setenv("SPEECH_KWS_RUNS_DIR", str(empty_dir))

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = at.slider(key="cooldown_ms").set_value(0).run()
    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    at = _find_selectbox(at, "clip_word").select("up").run()

    wav_left = encode_wav_bytes(synthesize_command_waveform("left"))
    at = (
        at.file_uploader(key="wav_upload")
        .upload("left.wav", wav_left, "audio/wav")
        .run()
    )
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert at.dataframe[-1].value.iloc[0]["command"] == "left"

    at = _find_selectbox(at, "clip_source").select("Upload WAV").run()
    at = (
        _find_selectbox(at, "clip_source")
        .select("Built-in Synthesized Clips")
        .run()
    )
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert at.dataframe[-1].value.iloc[0]["command"] == "up"

    # Re-uploading identical WAV bytes after switching source uses the upload
    at = (
        at.file_uploader(key="wav_upload")
        .upload("left.wav", wav_left, "audio/wav")
        .run()
    )
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert at.dataframe[-1].value.iloc[0]["command"] == "left"


def test_snake_app_last_audio_heatmap_resamples_for_non_16khz_frontend(
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    class _Strict44kFrontend:
        name = "Strict44kFE"
        sample_rate = 44100

        def extract(self, waveform: np.ndarray) -> np.ndarray:
            arr = np.asarray(waveform, dtype=np.float32)
            if len(arr) != 44100:
                raise ValueError(f"Expected 44100 samples, got {len(arr)}")
            return np.ones((101, 16), dtype=np.float32)

    class _NoFeatPredictor:
        name = "NoFeatPredictor"
        frontend_name = "Strict44kFE"
        class_names = SNAKE_COMMANDS

        def __init__(self, frontend: Any) -> None:
            self.frontend = frontend

        def predict(
            self,
            audio_or_cmd: np.ndarray | str,
            *,
            sample_rate: int = SAMPLE_RATE,
        ) -> CommandPrediction:
            return CommandPrediction(
                command="go",
                raw_label="go",
                confidence=0.95,
                probs={c: 0.95 if c == "go" else 0.01 for c in SNAKE_COMMANDS},
                latency_ms=0.2,
                frontend_features=None,
                model_name=self.name,
                frontend_name=self.frontend.name,
            )

    at = AppTest.from_function(
        _run_injected_snake_app,
        kwargs={
            "frontend_registry": {"Strict44kFE": _Strict44kFrontend()},
            "model_factories": {
                "NoFeatPredictor": lambda fe: _NoFeatPredictor(fe)
            },
            "data_root": str(empty_dir),
            "runs_root": str(empty_dir),
        },
        default_timeout=15,
    ).run()
    assert not at.exception

    at = at.radio(key="input_mode").set_value("Audio Clip Replay").run()
    at = _find_button(at, "run_clip_btn").click().run()
    assert not at.exception
    assert len(at.get("image")) >= 1

    # Simulated control after Clip Replay also exercises fallback cleanly
    at = at.radio(key="input_mode").set_value("Simulated / Keyboard").run()
    at = _find_button(at, "btn_cmd_up").click().run()
    assert not at.exception
    assert len(at.get("image")) >= 1
