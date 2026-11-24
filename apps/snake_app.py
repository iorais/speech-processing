"""Interactive Streamlit Voice-Controlled Snake with front-end/model DI."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from speech_kws.data.constants import SAMPLE_RATE
from speech_kws.data.noise import (
    extract_noise_slice,
    load_noise_bank,
    mix_at_snr,
)
from speech_kws.data.ram_cache import load_wav_int16_fixed
from speech_kws.demo import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN_MS,
    DEFAULT_VAD_RMS_THRESHOLD,
    SNAKE_COMMANDS,
    TEMPLATE_WORDS,
    AcousticFrontend,
    CommandGate,
    CommandPrediction,
    CommandPredictor,
    EnergyTemplateKeywordPredictor,
    SnakeGame,
    SnakeState,
    VoiceSnakeController,
    build_default_frontend_registry,
    build_default_model_factories,
    build_synthetic_command_bank,
    build_synthetic_noise_bank,
    decode_wav_bytes,
    discover_checkpoints,
    encode_wav_bytes,
    normalize_waveform,
)

_KEY_TO_COMMAND: dict[str, str] = {
    "w": "up",
    "arrowup": "up",
    "up": "up",
    "s": "down",
    "arrowdown": "down",
    "down": "down",
    "a": "left",
    "arrowleft": "left",
    "left": "left",
    "d": "right",
    "arrowright": "right",
    "right": "right",
    "space": "go",
    "go": "go",
    "p": "stop",
    "stop": "stop",
    "tree": "tree",
}

_DIR_LABELS: dict[tuple[int, int], str] = {
    (0, -1): "UP (0, -1)",
    (0, 1): "DOWN (0, 1)",
    (-1, 0): "LEFT (-1, 0)",
    (1, 0): "RIGHT (1, 0)",
}

# 6-stop viridis-inspired RGB LUT in [0, 255] for fast zero-Matplotlib heatmaps.
_VIRIDIS_STOPS = np.array(
    [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ],
    dtype=np.float32,
)


def parse_app_cli_args(
    argv: list[str] | None = None,
) -> tuple[Path | None, Path | None]:
    """Parse optional --data-root and --runs-root flags safely under pytest."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--runs-root", type=Path, default=None)
    args, _ = parser.parse_known_args(argv)
    return args.data_root, args.runs_root


@st.cache_data(show_spinner="Loading GSC v2 test clips...")
def load_gsc_test_index(
    data_root_str: str,
) -> tuple[dict[str, list[str]], dict[str, Any] | None]:
    """Load GSC v2 test clips for Snake words + 'tree' and noise manifest."""
    root = Path(data_root_str)
    manifest_path = root / "manifests" / "gsc_v2_manifest.csv"
    df = pd.read_csv(manifest_path)
    sub = df[(df["split"] == "test") & (df["word"].isin(TEMPLATE_WORDS))]
    by_word: dict[str, list[str]] = {}
    for word in TEMPLATE_WORDS:
        paths = sub[sub["word"] == word]["rel_path"].astype(str).tolist()
        if paths:
            by_word[word] = paths[:100]

    noise_path = root / "manifests" / "noise_manifest.json"
    noise_manifest = (
        json.loads(noise_path.read_text(encoding="utf-8"))
        if noise_path.is_file()
        else None
    )
    return by_word, noise_manifest


@st.cache_resource(show_spinner="Loading noise corpus...")
def load_snake_noise_bank(
    data_root_str: str, noise_manifest_json: str
) -> dict[str, np.ndarray]:
    """Load cataloged noise waveforms keyed by noise ID."""
    manifest = json.loads(noise_manifest_json)
    return load_noise_bank(manifest, data_root=Path(data_root_str))


def render_feature_heatmap_rgb(
    features: np.ndarray, *, height: int = 160, width: int = 404
) -> np.ndarray:
    """Convert (T, D) features into a crisp (H, W, 3) uint8 RGB image."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Transpose so frequency/channel axis is vertical (low bin at bottom)
    img = np.flipud(arr.T)
    lo = float(np.percentile(img, 2.0))
    hi = float(np.percentile(img, 98.0))
    if hi - lo < 1e-6:
        norm = np.zeros_like(img, dtype=np.float32)
    else:
        norm = np.clip((img - lo) / (hi - lo), 0.0, 1.0)

    scaled = norm * float(len(_VIRIDIS_STOPS) - 1)
    idx_lo = np.floor(scaled).astype(np.int32)
    idx_hi = np.minimum(idx_lo + 1, len(_VIRIDIS_STOPS) - 1)
    frac = (scaled - idx_lo)[..., None]
    rgb = (1.0 - frac) * _VIRIDIS_STOPS[idx_lo] + frac * _VIRIDIS_STOPS[idx_hi]
    rgb_u8 = np.clip(rgb, 0.0, 255.0).astype(np.uint8)

    # Nearest-neighbor upscale without heavy external plotting dependencies
    row_idx = np.linspace(0, rgb_u8.shape[0] - 1, height).astype(np.int32)
    col_idx = np.linspace(0, rgb_u8.shape[1] - 1, width).astype(np.int32)
    return np.ascontiguousarray(rgb_u8[row_idx[:, None], col_idx[None, :]])


def render_board_html(state: SnakeState) -> str:
    """Render the 22x12 Snake board as self-contained CSS Grid HTML."""
    head = state.body[0] if state.body else None
    body_set = set(state.body[1:])
    cells: list[str] = []
    for y in range(state.rows):
        for x in range(state.cols):
            pos = (x, y)
            if pos == head:
                bg = "#22c55e"
                border = "#15803d"
                radius = "4px"
            elif pos in body_set:
                bg = "#4ade80"
                border = "#22c55e"
                radius = "3px"
            elif state.food is not None and pos == state.food:
                bg = "#ef4444"
                border = "#b91c1c"
                radius = "999px"
            else:
                bg = "#0f172a"
                border = "#1e293b"
                radius = "2px"
            cells.append(
                f'<div style="background:{bg};border:1px solid {border};'
                f'border-radius:{radius};aspect-ratio:1/1;"></div>'
            )

    grid_html = "".join(cells)
    badge_bg = "#16a34a" if state.running else "#475569"
    if state.won:
        badge_bg = "#eab308"
    elif state.game_over:
        badge_bg = "#dc2626"

    status_safe = html.escape(state.status)
    return (
        '<div style="background:#020617;padding:12px;border-radius:10px;'
        'border:1px solid #334155;max-width:680px;">'
        '<div style="display:flex;justify-content:space-between;'
        "align-items:center;margin-bottom:8px;color:#e2e8f0;"
        'font-family:monospace;font-size:13px;">'
        f"<span>Grid {state.cols}x{state.rows} | Steps: {state.step_count}"
        "</span>"
        f'<span style="background:{badge_bg};color:#fff;padding:2px 8px;'
        f'border-radius:999px;font-weight:600;">{status_safe}</span>'
        "</div>"
        '<div style="display:grid;'
        f"grid-template-columns:repeat({state.cols}, minmax(0, 1fr));"
        'gap:2px;">'
        f"{grid_html}"
        "</div></div>"
    )


def _probe_sounddevice_status() -> tuple[bool, str]:
    """Probe optional sounddevice availability safely for headless envs."""
    if importlib.util.find_spec("sounddevice") is None:
        return (
            False,
            "Continuous stream (sounddevice) unavailable — using browser "
            "microphone (st.audio_input @ 16 kHz) with Clip Replay / "
            "Simulated fallback.",
        )
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        dev = sd.query_devices(kind="input")
        dev_name = (
            dev.get("name", "default input")
            if isinstance(dev, dict)
            else "default input"
        )
        return (
            True,
            f"sounddevice input ready ({dev_name}); browser st.audio_input "
            "also active.",
        )
    except Exception as exc:  # pragma: no cover - hardware dependent
        return (
            False,
            f"sounddevice device unavailable ({exc}); using browser "
            "st.audio_input @ 16 kHz fallback.",
        )


def _build_predictor_with_fallback(
    model_key: str,
    model_factories: dict[str, Callable[[AcousticFrontend], CommandPredictor]],
    frontend: AcousticFrontend,
    existing: CommandPredictor | None = None,
) -> tuple[CommandPredictor, str | None]:
    """Build predictor from factory, falling back cleanly on load errors."""
    try:
        return model_factories[model_key](frontend), None
    except Exception as exc:
        err_msg = f"Failed to load model '{model_key}': {exc}"
        try:
            return EnergyTemplateKeywordPredictor(frontend), err_msg
        except Exception:
            if existing is not None:
                return existing, err_msg
            raise


def _ensure_session_controller(
    frontend_registry: dict[str, AcousticFrontend],
    model_factories: dict[str, Callable[[AcousticFrontend], CommandPredictor]],
    runs_root: Path | None,
) -> tuple[VoiceSnakeController, AcousticFrontend, CommandPredictor]:
    """Initialize or synchronize session-scoped SnakeGame and DI predictor."""
    if "snake_game" not in st.session_state:
        st.session_state["snake_game"] = SnakeGame(seed=42)
    if "snake_gate" not in st.session_state:
        st.session_state["snake_gate"] = CommandGate()

    fe_names = list(frontend_registry.keys())
    model_names = list(model_factories.keys())

    if "snake_controller" not in st.session_state:
        first_fe_key = fe_names[0]
        first_model_key = model_names[0]
        first_fe = frontend_registry[first_fe_key]
        init_pred, init_err = _build_predictor_with_fallback(
            first_model_key, model_factories, first_fe
        )
        st.session_state["snake_controller"] = VoiceSnakeController(
            predictor=init_pred,
            game=st.session_state["snake_game"],
            gate=st.session_state["snake_gate"],
            history_limit=30,
        )
        st.session_state["active_di_sig"] = (first_fe_key, first_model_key)
        if init_err is not None:
            st.session_state["di_load_error"] = init_err
        else:
            st.session_state.pop("di_load_error", None)

    controller: VoiceSnakeController = st.session_state["snake_controller"]

    with st.sidebar:
        st.header("Dependency Injection")
        fe_key = st.selectbox(
            "Acoustic Front-End", fe_names, key="frontend_select"
        )
        model_key = st.selectbox("KWS Model", model_names, key="model_select")

        st.header("Command Gate")
        conf_th = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(DEFAULT_CONFIDENCE_THRESHOLD),
            step=0.05,
            key="conf_threshold",
        )
        cooldown_ms = st.slider(
            "Cooldown (ms)",
            min_value=0,
            max_value=1000,
            value=int(DEFAULT_COOLDOWN_MS),
            step=25,
            key="cooldown_ms",
        )
        vad_rms = st.slider(
            "VAD RMS Threshold",
            min_value=0.0,
            max_value=0.05,
            value=float(DEFAULT_VAD_RMS_THRESHOLD),
            step=0.001,
            key="vad_threshold",
        )

        st.header("Simulation Controls")
        c_rst, c_step = st.columns(2)
        if c_rst.button("Reset Game", key="reset_game"):
            controller.reset()
            st.session_state.pop("last_audio", None)
            st.session_state.pop("last_mic_digest", None)
            st.session_state.pop("last_mic_error", None)
        if c_step.button("Step Tick", key="tick_game"):
            controller.tick()

        ckpts = discover_checkpoints(runs_root)
        if ckpts:
            st.caption(
                f"Discovered {len(ckpts)} checkpoint(s) in `{runs_root}`."
            )
        else:
            st.caption(
                "No trained checkpoints found in runs/; DSP Energy-Template "
                "& demo models active."
            )

    controller.gate.confidence_threshold = float(conf_th)
    controller.gate.cooldown_ms = float(cooldown_ms)
    controller.gate.vad_rms_threshold = float(vad_rms)

    selected_fe = frontend_registry[fe_key]
    active_sig = (fe_key, model_key)
    if st.session_state.get("active_di_sig") != active_sig:
        predictor, load_err = _build_predictor_with_fallback(
            model_key,
            model_factories,
            selected_fe,
            existing=controller.predictor,
        )
        controller.set_predictor(predictor)
        st.session_state["active_di_sig"] = active_sig
        if load_err is not None:
            st.session_state["di_load_error"] = load_err
        else:
            st.session_state.pop("di_load_error", None)

    if st.session_state.get("di_load_error"):
        st.error(st.session_state["di_load_error"])

    return controller, selected_fe, controller.predictor


def render_snake_app(
    frontend_registry: dict[str, AcousticFrontend] | None = None,
    model_factories: dict[str, Callable[[AcousticFrontend], CommandPredictor]]
    | None = None,
    *,
    data_root: Path | None = None,
    runs_root: Path | None = None,
    configure_page: bool = True,
) -> None:
    """Render the Voice-Controlled Snake Streamlit app with full DI support."""
    if configure_page:
        try:
            st.set_page_config(
                page_title="Voice-Controlled Snake (KWS DI)",
                page_icon="🐍",
                layout="wide",
            )
        except Exception:
            pass

    from speech_kws.demo import resolve_data_root, resolve_runs_root

    resolved_data = resolve_data_root(data_root)
    resolved_runs = resolve_runs_root(runs_root)

    fe_reg = (
        frontend_registry
        if frontend_registry is not None
        else build_default_frontend_registry()
    )
    m_factories = (
        model_factories
        if model_factories is not None
        else build_default_model_factories(resolved_runs)
    )

    controller, selected_fe, predictor = _ensure_session_controller(
        fe_reg, m_factories, resolved_runs
    )

    st.title("🐍 Voice-Controlled Snake — Swappable Front-End & Model DI")
    st.caption(
        f"Active DI: {predictor.name} | Front-End: {predictor.frontend_name} | "
        "Commands: up, down, left, right, stop, go"
    )

    has_gsc = (
        resolved_data is not None
        and (resolved_data / "manifests" / "gsc_v2_manifest.csv").is_file()
    )
    gsc_clips: dict[str, list[str]] = {}
    noise_bank: dict[str, np.ndarray] = build_synthetic_noise_bank()
    if has_gsc and resolved_data is not None:
        gsc_clips, noise_manifest = load_gsc_test_index(str(resolved_data))
        if noise_manifest is not None:
            try:
                loaded_noise = load_snake_noise_bank(
                    str(resolved_data), json.dumps(noise_manifest)
                )
                noise_bank.update(loaded_noise)
            except Exception:
                pass

    input_mode = st.radio(
        "Input Mode",
        ["Simulated / Keyboard", "Audio Clip Replay", "Live Microphone"],
        horizontal=True,
        key="input_mode",
    )

    if input_mode == "Simulated / Keyboard":
        st.caption(
            "Keyboard/Simulated controls: click buttons or type "
            "w/a/s/d/up/down/left/right/stop/go/tree."
        )
        b_cols = st.columns(8)
        btn_specs = [
            ("Up", "btn_cmd_up", "up"),
            ("Down", "btn_cmd_down", "down"),
            ("Left", "btn_cmd_left", "left"),
            ("Right", "btn_cmd_right", "right"),
            ("Stop", "btn_cmd_stop", "stop"),
            ("Go", "btn_cmd_go", "go"),
            ("Tree (OOV)", "btn_cmd_tree", "tree"),
        ]
        for col, (lbl, key, cmd) in zip(b_cols[:7], btn_specs, strict=True):
            if col.button(lbl, key=key):
                controller.process_input(
                    cmd,
                    bypass_gate=True,
                    auto_step=True,
                    source="simulated",
                )
        if b_cols[7].button("Step Tick", key="btn_step_tick"):
            controller.tick()

        q_col1, q_col2 = st.columns([3, 1])
        quick_raw = q_col1.text_input(
            "Quick Command / Key (w/a/s/d/up/down/left/right/stop/go/tree)",
            key="quick_cmd_input",
        )
        if q_col2.button("Send Quick Command", key="btn_send_quick_cmd"):
            mapped = _KEY_TO_COMMAND.get(
                quick_raw.strip().lower(), quick_raw.strip().lower()
            )
            if mapped:
                controller.process_input(
                    mapped,
                    bypass_gate=True,
                    auto_step=True,
                    source="keyboard",
                )

    elif input_mode == "Audio Clip Replay":
        source_options = (
            ["GSC v2 Test Clips", "Built-in Synthesized Clips", "Upload WAV"]
            if gsc_clips
            else ["Built-in Synthesized Clips", "Upload WAV"]
        )
        clip_source = st.selectbox(
            "Clip Source", source_options, key="clip_source"
        )
        synth_bank = build_synthetic_command_bank()

        c1, c2, c3 = st.columns(3)
        selected_wav: np.ndarray | None = None
        word = list(TEMPLATE_WORDS)[0]
        utt = ""
        if clip_source == "GSC v2 Test Clips" and gsc_clips:
            word = c1.selectbox(
                "Command Word", list(gsc_clips.keys()), key="clip_word"
            )
            utt = c2.selectbox(
                "GSC v2 Utterance", gsc_clips[word], key="clip_utterance"
            )
            source_sig: tuple[str, str | None, str | None] = (
                "gsc",
                word,
                utt,
            )
        elif clip_source == "Built-in Synthesized Clips":
            word = c1.selectbox(
                "Command Word", list(TEMPLATE_WORDS), key="clip_word"
            )
            source_sig = ("synth", word, None)
        else:
            source_sig = ("upload", None, None)

        uploaded = c1.file_uploader(
            "Upload WAV file (16 kHz mono preferred)",
            type=["wav"],
            key="wav_upload",
        )
        prev_source_sig = st.session_state.get("last_clip_source_sig")
        source_changed = (
            prev_source_sig is not None and prev_source_sig != source_sig
        )
        st.session_state["last_clip_source_sig"] = source_sig

        if uploaded is not None:
            upload_digest = (
                getattr(uploaded, "file_id", None),
                uploaded.name,
                hashlib.sha256(uploaded.getvalue()).hexdigest(),
            )
            is_new_upload = (
                st.session_state.get("last_wav_upload_digest") != upload_digest
            )
            if is_new_upload:
                st.session_state["last_wav_upload_digest"] = upload_digest
                st.session_state["prefer_uploaded_wav"] = True
            elif source_changed:
                st.session_state["prefer_uploaded_wav"] = False
        else:
            st.session_state.pop("last_wav_upload_digest", None)
            st.session_state["prefer_uploaded_wav"] = False

        use_uploaded = clip_source == "Upload WAV" or bool(
            st.session_state.get("prefer_uploaded_wav", False)
        )
        if use_uploaded and uploaded is not None:
            try:
                selected_wav = decode_wav_bytes(uploaded.getvalue())
            except Exception as exc:
                st.error(f"Could not decode audio: {exc}")
                selected_wav = None
        elif clip_source == "GSC v2 Test Clips" and gsc_clips:
            if resolved_data is not None:
                wav_path = resolved_data / "raw" / "speech_commands_v0.02" / utt
                selected_wav = (
                    load_wav_int16_fixed(wav_path).astype(np.float32) / 32768.0
                )
        elif clip_source == "Built-in Synthesized Clips":
            selected_wav = synth_bank[word]

        noise_choices = ["Clean (No Noise)", *list(noise_bank.keys())]
        noise_choice = c2.selectbox(
            "Noise Overlay", noise_choices, key="clip_noise_id"
        )
        snr_db = c3.slider(
            "SNR (dB)",
            min_value=-5,
            max_value=25,
            value=10,
            step=1,
            key="clip_snr_db",
        )

        if selected_wav is not None:
            clip_wav = normalize_waveform(selected_wav)
            if noise_choice != "Clean (No Noise)":
                noise_slice = extract_noise_slice(
                    noise_bank[noise_choice], start_sample=0
                )
                clip_wav = mix_at_snr(
                    clip_wav, noise_slice, snr_db=float(snr_db)
                )
            st.session_state["preview_audio"] = clip_wav

            if st.button("Run Inference & Step", key="run_clip_btn"):
                st.session_state["last_audio"] = clip_wav
                controller.process_input(
                    clip_wav,
                    sample_rate=SAMPLE_RATE,
                    auto_step=True,
                    source="clip_replay",
                )

        playback_wav = st.session_state.get(
            "last_audio", st.session_state.get("preview_audio")
        )
        if playback_wav is not None:
            st.audio(
                encode_wav_bytes(playback_wav, normalize_peak=True),
                format="audio/wav",
            )

    else:
        _, sd_msg = _probe_sounddevice_status()
        st.info(sd_msg)
        rec = st.audio_input(
            "Record voice command (16 kHz)",
            sample_rate=SAMPLE_RATE,
            key="mic_audio_input",
        )
        if rec is not None:
            raw_bytes = rec.getvalue()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if st.session_state.get("last_mic_digest") != digest:
                st.session_state["last_mic_digest"] = digest
                try:
                    mic_wav = decode_wav_bytes(raw_bytes)
                except Exception as exc:
                    st.session_state["last_mic_error"] = (
                        f"Could not decode audio: {exc}"
                    )
                else:
                    st.session_state.pop("last_mic_error", None)
                    st.session_state["last_audio"] = mic_wav
                    controller.process_input(
                        mic_wav,
                        sample_rate=SAMPLE_RATE,
                        auto_step=True,
                        source="microphone",
                    )
            if st.session_state.get("last_mic_error"):
                st.error(st.session_state["last_mic_error"])
        else:
            st.session_state.pop("last_mic_error", None)
        if st.session_state.get("last_audio") is not None:
            st.audio(
                encode_wav_bytes(
                    st.session_state["last_audio"], normalize_peak=True
                ),
                format="audio/wav",
            )

    state = controller.game.snapshot()
    last_pred: CommandPrediction | None = controller.last_prediction

    left_col, right_col = st.columns([1.15, 1.0])
    with left_col:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score", str(state.score))
        m2.metric("Status", state.status)
        m3.metric("Direction", _DIR_LABELS.get(state.direction, "RIGHT"))
        m4.metric(
            "Last Command",
            last_pred.raw_label
            if last_pred is not None and last_pred.raw_label
            else "-",
        )
        st.html(render_board_html(state))

    with right_col:
        st.subheader("Front-End Acoustic Features & Telemetry")
        feats_to_show: np.ndarray | None = (
            last_pred.frontend_features if last_pred is not None else None
        )
        feats_fe_name = (
            last_pred.frontend_name
            if last_pred is not None and feats_to_show is not None
            else selected_fe.name
        )
        if (
            feats_to_show is None
            and st.session_state.get("last_audio") is not None
        ):
            try:
                raw_audio = st.session_state["last_audio"]
                fe_sr = int(getattr(selected_fe, "sample_rate", SAMPLE_RATE))
                if fe_sr > 0 and fe_sr != SAMPLE_RATE:
                    target_len = max(
                        1, int(round(len(raw_audio) * fe_sr / SAMPLE_RATE))
                    )
                    fe_audio = normalize_waveform(
                        raw_audio,
                        target_len=target_len,
                        sample_rate=SAMPLE_RATE,
                        target_sample_rate=fe_sr,
                    )
                else:
                    fe_audio = raw_audio
                feats_to_show = selected_fe.extract(fe_audio)
                feats_fe_name = selected_fe.name
            except Exception:
                feats_to_show = None

        if feats_to_show is not None and feats_to_show.size > 0:
            rgb = render_feature_heatmap_rgb(feats_to_show)
            st.image(
                rgb,
                caption=f"{feats_fe_name} features {feats_to_show.shape}",
                width="stretch",
            )
        else:
            st.caption(
                "Run Audio Clip Replay or Live Microphone to inspect front-end "
                "feature maps."
            )

        if last_pred is not None and last_pred.probs:
            top_probs = sorted(
                last_pred.probs.items(), key=lambda kv: kv[1], reverse=True
            )[:6]
            prob_df = pd.DataFrame(
                [
                    {
                        "label": lbl,
                        "probability": round(float(p), 4),
                        "snake_cmd": lbl in SNAKE_COMMANDS,
                    }
                    for lbl, p in top_probs
                ]
            )
            st.dataframe(prob_df, width="stretch", hide_index=True)

        if controller.history:
            log_df = pd.DataFrame(list(reversed(controller.history)))
            st.dataframe(log_df, width="stretch", hide_index=True)
        else:
            st.caption("No commands processed yet.")


def main() -> None:
    """CLI/Streamlit entrypoint for Voice-Controlled Snake."""
    data_root_arg, runs_root_arg = parse_app_cli_args()
    render_snake_app(
        data_root=data_root_arg,
        runs_root=runs_root_arg,
        configure_page=True,
    )


if __name__ == "__main__":
    main()
