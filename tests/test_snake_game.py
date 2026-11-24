"""TDD unit and DI integration tests for Voice-Controlled Snake core."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.data.noise import extract_noise_slice, mix_at_snr
from speech_kws.demo import (
    SNAKE_COMMANDS,
    AcousticFrontend,
    CallableFrontendAdapter,
    CommandGate,
    CommandPrediction,
    CommandPredictor,
    ComposedFrontendModelPredictor,
    ConformerKWSPredictor,
    DeterministicCommandPredictor,
    EnergyTemplateKeywordPredictor,
    FeatureClassifier,
    KWSAdapterPredictor,
    MockCommandPredictor,
    MockFrontend,
    SnakeGame,
    TorchFrontendAdapter,
    VoiceSnakeController,
    build_synthetic_command_bank,
    build_synthetic_noise_bank,
    compute_rms,
    decode_wav_bytes,
    discover_checkpoints,
    encode_wav_bytes,
    load_conformer_from_checkpoint,
    load_gmm_hmm_from_checkpoint,
    normalize_waveform,
    resolve_data_root,
    resolve_runs_root,
    synthesize_command_waveform,
)
from speech_kws.features import (
    extract_log_mel,
    extract_lpcc,
    extract_mfcc_39,
    extract_plp,
)
from speech_kws.models import ConformerKWS, LogMelFrontend, SincNetFrontend
from speech_kws.utils.config import save_config


class _CountingSpyPredictor:
    """Spy predictor that counts predict calls to test VAD pre-gating."""

    name = "spy_predictor"
    frontend_name = "mock_frontend"
    class_names = SNAKE_COMMANDS

    def __init__(self, command: str = "up", confidence: float = 0.95) -> None:
        self.call_count = 0
        self.command = command
        self.confidence = confidence

    def predict(
        self, audio_or_cmd: np.ndarray | str, *, sample_rate: int = SAMPLE_RATE
    ) -> CommandPrediction:
        self.call_count += 1
        cmd = (
            audio_or_cmd.strip().lower()
            if isinstance(audio_or_cmd, str)
            else self.command
        )
        return CommandPrediction(
            command=cmd if cmd in SNAKE_COMMANDS else None,
            raw_label=cmd,
            confidence=self.confidence,
            probs={c: 0.95 if c == cmd else 0.01 for c in SNAKE_COMMANDS},
            latency_ms=0.5,
            frontend_features=np.zeros((101, 80), dtype=np.float32),
            model_name=self.name,
            frontend_name=self.frontend_name,
        )


class _MeanEnergyClassifier:
    """Simple FeatureClassifier stub for ComposedFrontendModelPredictor."""

    name = "mean_energy_stub"
    class_names = SNAKE_COMMANDS

    def predict_logits_from_features(self, features: np.ndarray) -> np.ndarray:
        assert features.ndim == 2
        mean_val = float(np.mean(features))
        logits = np.full(len(SNAKE_COMMANDS), -2.0, dtype=np.float32)
        idx = 0 if mean_val > -10.0 else 1
        logits[idx] = 4.0
        return logits


class _Dummy35Adapter:
    """KWSModelAdapter stub returning fixed 35-class logits."""

    name = "dummy_35_adapter"
    protocol = "35class"

    def __init__(self, target_word: str) -> None:
        self.target_idx = CLASSES_35.index(target_word)

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        batch = waveforms.shape[0]
        logits = np.full((batch, len(CLASSES_35)), -5.0, dtype=np.float32)
        logits[:, self.target_idx] = 6.0
        return logits


def test_snake_initial_state_and_reset_determinism() -> None:
    game_a = SnakeGame(seed=123)
    game_b = SnakeGame(seed=123)
    state_a = game_a.snapshot()
    state_b = game_b.snapshot()

    assert state_a.cols == 22
    assert state_a.rows == 12
    assert state_a.body == [(6, 6), (5, 6), (4, 6)]
    assert state_a.direction == (1, 0)
    assert state_a.pending_direction == (1, 0)
    assert state_a.score == 0
    assert state_a.running is False
    assert state_a.game_over is False
    assert state_a.won is False
    assert state_a.status == "Paused"
    assert state_a.food == state_b.food
    assert state_a.food not in state_a.body

    game_a.apply_command("up")
    game_a.step()
    assert game_a.snapshot().step_count == 1
    reset_state = game_a.reset()
    assert reset_state == state_b


def test_snake_invalid_board_dimensions_raise() -> None:
    with pytest.raises(ValueError):
        SnakeGame(cols=3, rows=12)
    with pytest.raises(ValueError):
        SnakeGame(cols=22, rows=3)


def test_snake_commands_stop_go_autostart_and_180_guard() -> None:
    game = SnakeGame(seed=7)

    # Non-commands ignored
    ok, reason = game.apply_command("tree")
    assert not ok
    assert reason == "non_command"
    ok_none, _ = game.apply_command(None)
    assert not ok_none

    # Step while paused is no-op
    before = game.snapshot()
    assert game.step() == before

    # Directional command auto-starts when paused & alive
    ok, reason = game.apply_command("up")
    assert ok and reason == "accepted"
    assert game.running is True
    assert game.status == "Running"

    # Rapid 180-deg reversal against committed direction (1, 0) must be blocked
    ok_rev, reason_rev = game.apply_command("left")
    assert not ok_rev and reason_rev == "reversed_180"

    state = game.step()
    assert state.body[0] == (6, 5)
    assert state.direction == (0, -1)

    # Stop pauses without resetting
    ok_stop, reason_stop = game.apply_command("stop")
    assert ok_stop and reason_stop == "paused"
    assert game.running is False
    assert game.status == "Paused"
    paused_step = game.step()
    assert paused_step.body[0] == (6, 5)

    # Go resumes
    ok_go, reason_go = game.apply_command("go")
    assert ok_go and reason_go == "started"
    assert game.running is True
    assert game.step().body[0] == (6, 4)


def test_snake_wall_crash_and_restart_rules() -> None:
    game = SnakeGame(cols=8, rows=8, seed=1)
    game.apply_command("go")
    for _ in range(10):
        state = game.step()
        if state.game_over:
            break

    assert state.game_over is True
    assert state.running is False
    assert state.status == "Crashed!"

    # Directional command must NOT auto-start after crash
    ok_dir, reason_dir = game.apply_command("up")
    assert not ok_dir and reason_dir == "game_over"
    assert game.game_over is True

    # "go" resets and restarts after crash
    ok_go, _ = game.apply_command("go")
    assert ok_go
    restarted = game.snapshot()
    assert restarted.game_over is False
    assert restarted.running is True
    assert restarted.score == 0


def test_snake_eat_vacated_tail_self_crash_and_win() -> None:
    # 1. Eating food grows snake and increments score
    game = SnakeGame(cols=10, rows=10, seed=0)
    head = game.body[0]
    game.food = (head[0] + 1, head[1])
    game.apply_command("go")
    state = game.step()
    assert state.score == 1
    assert len(state.body) == 4
    assert state.food != (head[0] + 1, head[1])
    assert state.food not in state.body

    # 2. Moving into vacated tail cell when NOT eating must succeed
    game_tail = SnakeGame(cols=10, rows=10, seed=0)
    game_tail.body = [(5, 5), (5, 6), (4, 6), (4, 5)]
    game_tail.direction = (0, -1)
    game_tail.pending_direction = (-1, 0)
    game_tail.food = (0, 0)
    game_tail.running = True
    moved = game_tail.step()
    assert moved.game_over is False
    assert moved.body == [(4, 5), (5, 5), (5, 6), (4, 6)]

    # 3. Moving into non-tail body segment crashes
    game_crash = SnakeGame(cols=10, rows=10, seed=0)
    game_crash.body = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)]
    game_crash.direction = (0, -1)
    game_crash.pending_direction = (-1, 0)
    game_crash.food = (0, 0)
    game_crash.running = True
    crashed = game_crash.step()
    assert crashed.game_over is True
    assert crashed.status == "Crashed!"

    # 4. Full-board win on 4x4 grid when last free cell is eaten
    win_game = SnakeGame(cols=4, rows=4, seed=0)
    win_game.body = [
        (1, 0),
        (2, 0),
        (3, 0),
        (3, 1),
        (2, 1),
        (1, 1),
        (0, 1),
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 2),
        (3, 3),
        (2, 3),
        (1, 3),
        (0, 3),
    ]
    win_game.direction = (-1, 0)
    win_game.pending_direction = (-1, 0)
    win_game.food = (0, 0)
    win_game.score = 12
    win_game.running = True
    won_state = win_game.step()
    assert won_state.won is True
    assert won_state.game_over is True
    assert won_state.running is False
    assert won_state.food is None
    assert won_state.status == "You Win!"


def test_waveform_normalization_and_wav_roundtrip_edge_cases() -> None:
    # Empty, short, 256-sample, NaN, int16, uint8, stereo, and 8kHz resample
    assert normalize_waveform(np.zeros(0, dtype=np.float32)).shape == (
        CLIP_SAMPLES,
    )
    short = normalize_waveform(np.ones(100, dtype=np.float32))
    assert short.shape == (CLIP_SAMPLES,)
    assert short.dtype == np.float32
    assert float(short[99]) == 1.0 and float(short[100]) == 0.0

    pcm16 = np.full((1, 16000), 16384, dtype=np.int16)
    norm16 = normalize_waveform(pcm16)
    assert norm16.shape == (CLIP_SAMPLES,)
    assert np.allclose(norm16, 0.5, atol=1e-4)

    uint8_arr = np.full(16000, 128, dtype=np.uint8)
    assert np.allclose(normalize_waveform(uint8_arr), 0.0)

    stereo = np.stack(
        [np.ones(16000, dtype=np.float32), np.zeros(16000, dtype=np.float32)],
        axis=1,
    )
    assert np.allclose(normalize_waveform(stereo), 0.5)

    nan_arr = np.full(16000, np.nan, dtype=np.float32)
    norm_nan = normalize_waveform(nan_arr)
    assert np.all(np.isfinite(norm_nan))
    assert compute_rms(norm_nan) == 0.0

    wav_8k = np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 8000.0).astype(
        np.float32
    )
    resampled = normalize_waveform(wav_8k, sample_rate=8000)
    assert resampled.shape == (CLIP_SAMPLES,)
    assert compute_rms(resampled) > 0.3

    # WAV roundtrip including silent audio (must not fail or produce NaNs)
    silent_bytes = encode_wav_bytes(np.zeros(1600, dtype=np.float32))
    decoded_silent = decode_wav_bytes(silent_bytes)
    assert decoded_silent.shape == (CLIP_SAMPLES,)
    assert compute_rms(decoded_silent) == 0.0


def test_command_gate_and_controller_vad_skip() -> None:
    gate = CommandGate(
        confidence_threshold=0.65,
        cooldown_ms=350.0,
        vad_rms_threshold=0.005,
    )
    spy = _CountingSpyPredictor(command="up", confidence=0.9)
    controller = VoiceSnakeController(predictor=spy, gate=gate, history_limit=5)

    # Silence skips inference entirely
    res_silent = controller.process_input(
        np.zeros(CLIP_SAMPLES, dtype=np.float32), timestamp_ms=100.0
    )
    assert spy.call_count == 0
    assert res_silent["gate"].reason == "silence"
    assert res_silent["applied"] is False

    # Active speech passes VAD and accepts first command
    tone = 0.2 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    ).astype(np.float32)
    res_ok = controller.process_input(tone, timestamp_ms=1000.0)
    assert spy.call_count == 1
    assert res_ok["gate"].accepted is True
    assert res_ok["applied"] is True

    # Cooldown rejects command within 350 ms
    res_cd = controller.process_input(tone, timestamp_ms=1200.0)
    assert res_cd["gate"].accepted is False
    assert res_cd["gate"].reason == "cooldown"

    # After cooldown expires, accepts again
    spy.command = "right"
    res_after = controller.process_input(tone, timestamp_ms=1400.0)
    assert res_after["gate"].accepted is True

    # Low confidence rejected
    spy.confidence = 0.40
    res_low = controller.process_input(tone, timestamp_ms=2000.0)
    assert res_low["gate"].accepted is False
    assert res_low["gate"].reason == "low_confidence"

    # Non-command rejected
    spy.confidence = 0.95
    spy.command = "tree"
    res_oov = controller.process_input(tone, timestamp_ms=3000.0)
    assert res_oov["gate"].accepted is False
    assert res_oov["gate"].reason == "non_command"

    # History bounded by history_limit=5
    for idx in range(5):
        controller.process_input("go", timestamp_ms=4000.0 + idx * 500.0)
    assert len(controller.history) == 5


def test_all_frontend_adapters_protocols_and_edge_inputs() -> None:
    frontends: list[AcousticFrontend] = [
        TorchFrontendAdapter(LogMelFrontend(), "log_mel_torch"),
        TorchFrontendAdapter(
            SincNetFrontend(init_mode="mel"), "sincnet_mel_torch"
        ),
        TorchFrontendAdapter(
            SincNetFrontend(init_mode="linear"), "sincnet_linear_torch"
        ),
        CallableFrontendAdapter(extract_log_mel, "log_mel"),
        CallableFrontendAdapter(extract_mfcc_39, "mfcc_39"),
        CallableFrontendAdapter(extract_lpcc, "lpcc"),
        CallableFrontendAdapter(extract_plp, "plp"),
        MockFrontend(),
    ]
    edge_inputs = [
        np.zeros(0, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(256, dtype=np.float32),
        np.full((1, CLIP_SAMPLES), 8192, dtype=np.int16),
        np.full(CLIP_SAMPLES, np.nan, dtype=np.float32),
    ]
    for fe in frontends:
        assert isinstance(fe, AcousticFrontend)
        for wav in edge_inputs:
            feats = fe.extract(wav)
            assert feats.ndim == 2
            assert feats.shape[0] == 101
            assert feats.dtype == np.float32
            assert np.all(np.isfinite(feats))


def test_di_with_multiple_distinct_predictors() -> None:
    # 1. DeterministicCommandPredictor & MockCommandPredictor alias
    det = DeterministicCommandPredictor(["go", "up", "right"])
    assert isinstance(det, CommandPredictor)
    assert MockCommandPredictor is DeterministicCommandPredictor
    ctrl = VoiceSnakeController(det)
    tone = 0.2 * np.ones(CLIP_SAMPLES, dtype=np.float32)
    assert ctrl.process_input(tone, timestamp_ms=0.0)["gate"].command == "go"
    assert ctrl.process_input(tone, timestamp_ms=500.0)["gate"].command == "up"
    assert (
        ctrl.process_input(tone, timestamp_ms=1000.0)["gate"].command == "right"
    )

    # 2. ComposedFrontendModelPredictor with injected frontend + classifier
    clf = _MeanEnergyClassifier()
    assert isinstance(clf, FeatureClassifier)
    composed = ComposedFrontendModelPredictor(
        TorchFrontendAdapter(SincNetFrontend(init_mode="mel"), "sincnet"), clf
    )
    assert isinstance(composed, CommandPredictor)
    ctrl.set_predictor(composed)
    pred = composed.predict(tone)
    assert pred.command in SNAKE_COMMANDS
    assert pred.frontend_features is not None
    assert pred.frontend_features.shape == (101, 80)

    # 3. EnergyTemplateKeywordPredictor backed by LogMel & SincNet frontends
    bank = build_synthetic_command_bank()
    for fe in [
        TorchFrontendAdapter(LogMelFrontend(), "log_mel_torch"),
        TorchFrontendAdapter(SincNetFrontend(init_mode="mel"), "sincnet_mel"),
        CallableFrontendAdapter(extract_mfcc_39, "mfcc_39"),
        CallableFrontendAdapter(extract_lpcc, "lpcc"),
        CallableFrontendAdapter(extract_plp, "plp"),
    ]:
        dsp_pred = EnergyTemplateKeywordPredictor(fe)
        assert isinstance(dsp_pred, CommandPredictor)
        for word in SNAKE_COMMANDS:
            out = dsp_pred.predict(bank[word])
            assert out.raw_label == word, f"{fe.name} missed {word}"
            assert out.command == word
            assert out.confidence >= 0.65
            assert out.frontend_features is not None

        # OOV distractor "tree" must NOT map to a snake command
        tree_out = dsp_pred.predict(bank["tree"])
        assert tree_out.raw_label == "tree"
        assert tree_out.command is None
        gate_tree = CommandGate().evaluate(tree_out, timestamp_ms=100.0)
        assert gate_tree.accepted is False
        assert gate_tree.reason == "non_command"

    # Verify SNR mixing degrades gracefully while preserving high-SNR accuracy
    noise_bank = build_synthetic_noise_bank()
    noise_slice = extract_noise_slice(
        noise_bank["synthetic_white"], 0, CLIP_SAMPLES
    )
    log_mel_dsp = EnergyTemplateKeywordPredictor(
        TorchFrontendAdapter(LogMelFrontend(), "log_mel_torch")
    )
    noisy_up = mix_at_snr(synthesize_command_waveform("up"), noise_slice, 10.0)
    assert log_mel_dsp.predict(noisy_up).command == "up"

    # 4. ConformerKWSPredictor & KWSAdapterPredictor (35-class filtering)
    conf_mel = ConformerKWSPredictor(ConformerKWS(LogMelFrontend()))
    conf_sinc = ConformerKWSPredictor.from_frontend(SincNetFrontend())
    for c_pred in (conf_mel, conf_sinc):
        assert isinstance(c_pred, CommandPredictor)
        out_c = c_pred.predict(bank["up"])
        assert len(out_c.probs) == len(CLASSES_35)
        assert out_c.frontend_features is not None
        assert out_c.frontend_features.shape == (101, 80)

    adapter_pred = KWSAdapterPredictor(
        _Dummy35Adapter("tree"),
        frontend=TorchFrontendAdapter(LogMelFrontend(), "log_mel_torch"),
    )
    out_35_tree = adapter_pred.predict(bank["tree"])
    assert out_35_tree.raw_label == "tree"
    assert out_35_tree.command is None

    adapter_left = KWSAdapterPredictor(_Dummy35Adapter("left"))
    out_35_left = adapter_left.predict(bank["left"])
    assert out_35_left.raw_label == "left"
    assert out_35_left.command == "left"
    assert out_35_left.confidence > 0.9


def test_path_resolution_and_checkpoint_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing/empty runs directory returns [] cleanly
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    assert discover_checkpoints(empty_runs) == []
    assert discover_checkpoints(tmp_path / "does_not_exist") == []

    # Explicit / env overrides do NOT silently fall back to main repo
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    monkeypatch.setenv("SPEECH_KWS_DATA_ROOT", str(empty_data))
    assert resolve_data_root() == empty_data
    assert resolve_runs_root(empty_runs) == empty_runs

    # Synthetic ConformerKWS checkpoint discovery & loading
    run_dir = tmp_path / "runs" / "sincnet_conformer_demo_s42"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    save_config(
        {
            "model": {"type": "conformer", "frontend": "sincnet"},
            "training": {"protocol": "35class"},
        },
        run_dir / "config.yaml",
    )
    model = ConformerKWS(SincNetFrontend(init_mode="mel"), num_classes=35)
    ckpt_path = ckpt_dir / "best.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    discovered = discover_checkpoints(tmp_path / "runs")
    assert len(discovered) == 1
    info = discovered[0]
    assert info.model_type == "conformer"
    assert info.frontend_type == "sincnet"
    assert info.checkpoint_path == ckpt_path

    loaded_predictor = load_conformer_from_checkpoint(info.checkpoint_path)
    assert isinstance(loaded_predictor, ConformerKWSPredictor)
    assert loaded_predictor.checkpoint_loaded is True
    out = loaded_predictor.predict(
        np.ones(CLIP_SAMPLES, dtype=np.float32) * 0.1
    )
    assert len(out.probs) == 35
    assert out.frontend_features is not None
    assert out.frontend_features.shape == (101, 80)


def test_command_gate_respects_custom_allowed_commands() -> None:
    gate = CommandGate(allowed_commands=("up", "down"))
    pred_up = CommandPrediction(
        command="up",
        raw_label="up",
        confidence=0.9,
        probs={"up": 0.9},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    pred_left = CommandPrediction(
        command="left",
        raw_label="left",
        confidence=0.9,
        probs={"left": 0.9},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    assert gate.evaluate(pred_up, timestamp_ms=0.0).accepted is True
    assert gate.evaluate(pred_left, timestamp_ms=500.0).accepted is False
    assert gate.evaluate(pred_left, timestamp_ms=500.0).reason == "non_command"


def test_non_16khz_frontend_adapters_and_energy_predictor() -> None:
    frontends: list[AcousticFrontend] = [
        CallableFrontendAdapter(extract_mfcc_39, "mfcc_44k", sample_rate=44100),
        TorchFrontendAdapter(
            LogMelFrontend(
                sample_rate=44100, n_fft=2048, win_length=1100, hop_length=441
            ),
            "log_mel_44k",
            sample_rate=44100,
        ),
        MockFrontend(name="mock_44k", sample_rate=44100),
    ]
    for fe in frontends:
        dsp = EnergyTemplateKeywordPredictor(fe)
        for word in SNAKE_COMMANDS:
            wav_44k = synthesize_command_waveform(word, sample_rate=44100)
            pred = dsp.predict(wav_44k, sample_rate=44100)
            assert pred.raw_label == word, f"{fe.name} missed {word}"
            assert pred.command == word
            assert pred.confidence >= 0.65

        tree_pred = dsp.predict(
            synthesize_command_waveform("tree", sample_rate=44100),
            sample_rate=44100,
        )
        assert tree_pred.raw_label == "tree"
        assert tree_pred.command is None

        # Resampling 16 kHz input into a 44.1 kHz front-end also preserves "go"
        go_16k = synthesize_command_waveform("go", sample_rate=SAMPLE_RATE)
        assert dsp.predict(go_16k, sample_rate=SAMPLE_RATE).command == "go"


def test_command_gate_vad_float64_precision_and_pcm_parity() -> None:
    gate = CommandGate(
        confidence_threshold=0.65, cooldown_ms=0.0, vad_rms_threshold=0.005
    )
    pred = CommandPrediction(
        command="up",
        raw_label="up",
        confidence=0.99,
        probs={"up": 0.99},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    spy = _CountingSpyPredictor(command="up", confidence=0.99)
    ctrl = VoiceSnakeController(spy, gate=CommandGate(cooldown_ms=0.0))

    wav_exact = np.full(CLIP_SAMPLES, 0.005, dtype=np.float64)
    assert gate.is_speech(wav_exact) is True
    assert gate.evaluate(pred, timestamp_ms=100.0, waveform=wav_exact).accepted
    res_exact = ctrl.process_input(wav_exact, timestamp_ms=200.0)
    assert res_exact["gate"].accepted is True
    assert spy.call_count == 1

    stereo_exact = np.full((2, CLIP_SAMPLES), 0.005, dtype=np.float64)
    assert gate.is_speech(stereo_exact) is True
    assert gate.evaluate(
        pred, timestamp_ms=300.0, waveform=stereo_exact
    ).accepted
    assert ctrl.process_input(stereo_exact, timestamp_ms=400.0)["gate"].accepted
    assert spy.call_count == 2

    below_inputs: list[np.ndarray] = [
        np.full(CLIP_SAMPLES, 0.004999, dtype=np.float64),
        np.full(CLIP_SAMPLES, 0.0049, dtype=np.float32),
        np.full(CLIP_SAMPLES, 100, dtype=np.int16),
        np.full(CLIP_SAMPLES, 100_000, dtype=np.int32),
        np.full(CLIP_SAMPLES, 128, dtype=np.uint8),
    ]
    for idx, wav_low in enumerate(below_inputs):
        assert gate.is_speech(wav_low) is False
        dec = gate.evaluate(
            pred, timestamp_ms=500.0 + idx * 100.0, waveform=wav_low
        )
        assert dec.accepted is False and dec.reason == "silence"
        res_low = ctrl.process_input(wav_low, timestamp_ms=1500.0 + idx * 100.0)
        assert res_low["gate"].accepted is False
        assert res_low["gate"].reason == "silence"
    assert spy.call_count == 2

    wav_int16_active = np.full(CLIP_SAMPLES, 500, dtype=np.int16)
    assert gate.is_speech(wav_int16_active) is True
    assert gate.evaluate(
        pred, timestamp_ms=3000.0, waveform=wav_int16_active
    ).accepted
    assert (
        ctrl.process_input(wav_int16_active, timestamp_ms=3100.0)[
            "gate"
        ].accepted
        is True
    )
    assert spy.call_count == 3


def test_stereo_short_channel_heuristic_and_empty_2d() -> None:
    stereo_2_8 = np.ones((2, 8), dtype=np.float32) * 0.3
    norm_2_8 = normalize_waveform(stereo_2_8)
    assert np.count_nonzero(norm_2_8) == 8
    assert np.allclose(norm_2_8[:8], 0.3)
    assert np.allclose(norm_2_8[8:], 0.0)

    stereo_8_2 = np.ones((8, 2), dtype=np.float32) * 0.25
    norm_8_2 = normalize_waveform(stereo_8_2)
    assert np.count_nonzero(norm_8_2) == 8
    assert np.allclose(norm_8_2[:8], 0.25)

    empty_2d = normalize_waveform(np.zeros((2, 0), dtype=np.float32))
    assert empty_2d.shape == (CLIP_SAMPLES,)
    assert compute_rms(empty_2d) == 0.0


def test_load_conformer_from_checkpoint_direct_run_dir_layout(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "direct_sincnet_run"
    run_dir.mkdir(parents=True)
    save_config(
        {"model": {"type": "conformer", "frontend": "sincnet"}},
        run_dir / "config.yaml",
    )
    model = ConformerKWS(SincNetFrontend(init_mode="mel"), num_classes=35)
    ckpt_path = run_dir / "best.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    loaded = load_conformer_from_checkpoint(ckpt_path)
    assert loaded.name == "Conformer (direct_sincnet_run)"
    assert loaded.frontend_name.startswith("SincNet")


class _HighBandClassifier:
    """Classifier distinguishing >8 kHz energy from low-band energy."""

    name = "high_band_clf"
    class_names = SNAKE_COMMANDS

    def predict_logits_from_features(self, features: np.ndarray) -> np.ndarray:
        logits = np.full(len(SNAKE_COMMANDS), -5.0, dtype=np.float32)
        hi = float(np.mean(features[:, 50:]))
        lo = float(np.mean(features[:, :20]))
        logits[0 if hi > lo + 2.0 else 1] = 5.0
        return logits


def test_controller_process_input_preserves_44k_bandwidth() -> None:
    pred = ComposedFrontendModelPredictor(
        MockFrontend(sample_rate=44100), _HighBandClassifier()
    )
    t = np.arange(44100, dtype=np.float32) / 44100.0
    tone_14k = 0.5 * np.sin(2.0 * np.pi * 14000.0 * t)

    direct = pred.predict(tone_14k, sample_rate=44100)
    ctrl_res = VoiceSnakeController(pred).process_input(
        tone_14k, sample_rate=44100, timestamp_ms=1000.0
    )
    assert direct.command == "up"
    assert ctrl_res["prediction"].command == "up"
    assert ctrl_res["gate"].accepted is True
    assert ctrl_res["gate"].command == "up"


def test_kws_adapter_predictor_preserves_44k_frontend_features() -> None:
    fe = MockFrontend(sample_rate=44100)
    t = np.arange(44100, dtype=np.float32) / 44100.0
    tone_12k = 0.5 * np.sin(2.0 * np.pi * 12000.0 * t)

    pred = KWSAdapterPredictor(_Dummy35Adapter("up"), frontend=fe).predict(
        tone_12k, sample_rate=44100
    )
    assert pred.frontend_features is not None
    assert np.allclose(pred.frontend_features, fe.extract(tone_12k), atol=1e-4)


def test_conformer_predictor_supports_44k_frontend() -> None:
    conf_44k = ConformerKWSPredictor(
        ConformerKWS(LogMelFrontend(sample_rate=44100, n_fft=2048))
    )
    wav_44k = synthesize_command_waveform("up", sample_rate=44100)
    out = conf_44k.predict(wav_44k, sample_rate=44100)
    assert out.frontend_features is not None
    assert out.frontend_features.shape == (276, 80)


def test_normalize_waveform_stereo_nonfinite_zero_warnings() -> None:
    stereo_inf = np.array(
        [[np.inf, 0.1, np.nan, -np.inf], [-np.inf, 0.2, 0.3, np.inf]],
        dtype=np.float32,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = normalize_waveform(stereo_inf, target_len=4)
    assert len(caught) == 0
    assert np.allclose(
        out, np.array([0.0, 0.15, 0.15, 0.0], dtype=np.float32), atol=1e-6
    )


def test_load_gmm_hmm_from_checkpoint_resolves_run_dir_name(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "gmm_hmm_demo_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "model.pkl"
    with ckpt_path.open("wb") as fh:
        pickle.dump(_Dummy35Adapter("go"), fh)

    loaded = load_gmm_hmm_from_checkpoint(ckpt_path)
    assert loaded.name == "GMM-HMM (gmm_hmm_demo_run)"
    assert loaded.predict(np.ones(CLIP_SAMPLES, dtype=np.float32)).command == (
        "go"
    )


def test_snake_game_aliases_strict_gate_and_default_energy_predictor() -> None:
    game = SnakeGame(seed=42)
    assert game.width == game.cols == 22
    assert game.height == game.rows == 12
    assert game.head == game.body[0]

    gate = CommandGate(confidence_threshold=0.65, cooldown_ms=0.0)
    pred_at_boundary = CommandPrediction(
        command="up",
        raw_label="up",
        confidence=0.65,
        probs={"up": 0.65},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    dec_eq = gate.evaluate(pred_at_boundary, timestamp_ms=100.0)
    assert dec_eq.accepted is False
    assert dec_eq.reason == "low_confidence"

    pred_above = CommandPrediction(
        command="up",
        raw_label="up",
        confidence=0.6501,
        probs={"up": 0.6501},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    assert gate.evaluate(pred_above, timestamp_ms=200.0).accepted is True

    default_dsp = EnergyTemplateKeywordPredictor()
    out = default_dsp.predict(synthesize_command_waveform("go"))
    assert 0.0 <= out.confidence <= 1.0
    assert isinstance(out.probs, dict)


def test_command_gate_rejects_nonfinite_confidence_and_params() -> None:
    for bad_kwargs in (
        {"confidence_threshold": float("nan")},
        {"cooldown_ms": float("inf")},
        {"vad_rms_threshold": float("-inf")},
    ):
        with pytest.raises(ValueError, match="finite"):
            CommandGate(**bad_kwargs)

    gate = CommandGate(confidence_threshold=0.65, cooldown_ms=350.0)
    for bad_conf in (float("nan"), float("inf"), float("-inf")):
        pred_bad = CommandPrediction(
            command="up",
            raw_label="up",
            confidence=bad_conf,
            probs={"up": 0.9},
            latency_ms=1.0,
            frontend_features=None,
            model_name="m",
            frontend_name="f",
        )
        dec = gate.evaluate(pred_bad, timestamp_ms=100.0)
        assert dec.accepted is False
        assert dec.reason == "low_confidence"

    pred_ok = CommandPrediction(
        command="up",
        raw_label="up",
        confidence=0.95,
        probs={"up": 0.95},
        latency_ms=1.0,
        frontend_features=None,
        model_name="m",
        frontend_name="f",
    )
    with pytest.raises(ValueError, match="timestamp_ms"):
        gate.evaluate(pred_ok, timestamp_ms=float("nan"))

    assert gate.evaluate(pred_ok, timestamp_ms=100.0).accepted is True
    assert gate.evaluate(pred_ok, timestamp_ms=200.0).reason == "cooldown"

    spy = _CountingSpyPredictor(command="go", confidence=float("nan"))
    ctrl = VoiceSnakeController(spy, gate=CommandGate(cooldown_ms=350.0))
    tone = np.full(CLIP_SAMPLES, 0.2, dtype=np.float32)
    res_nan = ctrl.process_input(tone, timestamp_ms=1000.0)
    assert res_nan["gate"].accepted is False
    assert res_nan["gate"].reason == "low_confidence"
    assert res_nan["applied"] is False
    assert ctrl.game.running is False

    with pytest.raises(ValueError, match="timestamp_ms"):
        ctrl.process_input(tone, timestamp_ms=float("nan"))
