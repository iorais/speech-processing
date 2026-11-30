"""Live 4-Model On-Device KWS Demo for Apple Silicon (Dec 3 Presentation).

Features:
- Concurrent 4-model inference (GMM-HMM, Mel-Conformer, SincNet-Conformer
  synchronously + Whisper-tiny on a non-blocking async thread) with startup
  MPS warmup.
- Classroom-proof Replay Test Clip + SNR Slider fallback (Clean to -5 dB on
  held-out GSC or unseen OOD DEMAND noise) alongside Live Microphone input.
- Side-by-side live Log-Mel vs. learned SincNet activation heatmaps with a
  4 kHz dashed marker highlighting the fricative band ("tree" vs. "three").
- Integrated Voice-Controlled Snake tab driven by any of the 4 models.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.data.noise import (
    extract_noise_slice,
    load_noise_bank,
    mix_at_snr,
)
from speech_kws.data.ram_cache import load_wav_int16_fixed
from speech_kws.demo import (
    CURATED_DEMO_WORDS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN_MS,
    DEFAULT_VAD_RMS_THRESHOLD,
    MODEL_DISPLAY_NAMES,
    SNAKE_COMMANDS,
    CommandGate,
    DeterministicCommandPredictor,
    FourModelEngine,
    FourModelInferenceResult,
    MockFrontend,
    SnakeGame,
    SnakeState,
    VoiceSnakeController,
    build_synthetic_command_bank,
    build_synthetic_noise_bank,
    decode_wav_bytes,
    encode_wav_bytes,
    render_heatmap_rgb,
    resolve_data_root,
    resolve_runs_root,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_demo_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse optional CLI flags safely under pytest/Streamlit."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument(
        "--mock-models",
        action="store_true",
        default=os.environ.get("SPEECH_KWS_DEMO_MOCK", "").lower()
        in ("1", "true", "yes"),
    )
    args, _ = parser.parse_known_args(argv)
    return args


def _build_mock_engine() -> FourModelEngine:
    """Build lightweight deterministic 4-model engine for offline tests."""
    fe_mel = MockFrontend(n_bins=80, n_frames=101, name="Log-Mel (80)")
    fe_sinc = MockFrontend(n_bins=80, n_frames=101, name="SincNet (mel)")
    predictors = {
        "gmm_hmm": DeterministicCommandPredictor(
            default_command="tree",
            confidence=0.72,
            latency_ms=14.2,
            name=MODEL_DISPLAY_NAMES["gmm_hmm"],
            class_names=CLASSES_35,
        ),
        "mel_conformer": DeterministicCommandPredictor(
            default_command="tree",
            confidence=0.94,
            latency_ms=2.2,
            name=MODEL_DISPLAY_NAMES["mel_conformer"],
            frontend=fe_mel,
            class_names=CLASSES_35,
        ),
        "sincnet_mel": DeterministicCommandPredictor(
            default_command="tree",
            confidence=0.91,
            latency_ms=2.8,
            name=MODEL_DISPLAY_NAMES["sincnet_mel"],
            frontend=fe_sinc,
            class_names=CLASSES_35,
        ),
        "whisper_tiny": DeterministicCommandPredictor(
            default_command="tree",
            confidence=0.97,
            latency_ms=9.5,
            name=MODEL_DISPLAY_NAMES["whisper_tiny"],
            class_names=CLASSES_35,
        ),
    }
    engine = FourModelEngine(
        predictors=predictors,
        device_labels={k: "cpu (mock)" for k in predictors},
    )
    engine.warmup()
    return engine


@st.cache_resource(show_spinner="Loading & warming up 4 models on device...")
def get_four_model_engine(
    runs_root_str: str | None,
    include_sincnet_linear: bool,
    include_whisper: bool,
    mock_models: bool,
) -> FourModelEngine:
    """Load and warm up the 4-model inference engine once per server."""
    if mock_models:
        return _build_mock_engine()
    engine = FourModelEngine.from_runs_root(
        runs_root=runs_root_str,
        device="auto",
        include_sincnet_linear=include_sincnet_linear,
        include_whisper=include_whisper,
    )
    if not engine.predictors:
        return _build_mock_engine()
    return engine


@st.cache_data(show_spinner="Indexing GSC v2 held-out test clips...")
def load_replay_index(
    data_root_str: str | None,
) -> tuple[dict[str, list[str]], dict[str, Any] | None]:
    """Index held-out GSC v2 test clips across all 35 words + noise manifest."""
    if data_root_str is None:
        return {}, None
    root = Path(data_root_str)
    manifest_path = root / "manifests" / "gsc_v2_manifest.csv"
    if not manifest_path.is_file():
        return {}, None
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"]
    by_word: dict[str, list[str]] = {}
    for word in CLASSES_35:
        paths = (
            test_df[test_df["word"] == word]["rel_path"]
            .astype(str)
            .tolist()[:80]
        )
        if paths:
            by_word[word] = paths
    noise_path = root / "manifests" / "noise_manifest.json"
    noise_manifest = (
        json.loads(noise_path.read_text(encoding="utf-8"))
        if noise_path.is_file()
        else None
    )
    return by_word, noise_manifest


@st.cache_resource(show_spinner="Loading held-out test noise bank...")
def get_noise_bank_cached(
    data_root_str: str | None,
    noise_manifest: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    """Load real test noise recordings or fall back to synthetic noises."""
    if data_root_str is not None and noise_manifest is not None:
        try:
            return load_noise_bank(noise_manifest, data_root=data_root_str)
        except Exception:
            pass
    return build_synthetic_noise_bank(SAMPLE_RATE)


def _render_snake_svg(state: SnakeState) -> str:
    """Render compact crisp SVG Snake grid."""
    cell = 26
    width = state.cols * cell
    height = state.rows * cell
    rects: list[str] = [
        f'<rect x="0" y="0" width="{width}" height="{height}" '
        f'fill="#0f172a" rx="8"/>'
    ]
    for r in range(state.rows):
        for c in range(state.cols):
            rects.append(
                f'<rect x="{c * cell}" y="{r * cell}" width="{cell}" '
                f'height="{cell}" fill="none" stroke="#1e293b" '
                f'stroke-width="1"/>'
            )
    if state.food is not None:
        fx, fy = state.food
        rects.append(
            f'<circle cx="{fx * cell + cell / 2}" cy="{fy * cell + cell / 2}" '
            f'r="{cell * 0.36}" fill="#f59e0b"/>'
        )
    for idx, (sx, sy) in enumerate(state.body):
        fill = "#22c55e" if idx == 0 else "#15803d"
        rects.append(
            f'<rect x="{sx * cell + 2}" y="{sy * cell + 2}" '
            f'width="{cell - 4}" height="{cell - 4}" rx="4" fill="{fill}"/>'
        )
    body = "".join(rects)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="320" '
        f'style="max-width:100%;height:auto;border-radius:8px;">{body}</svg>'
    )


def _load_replay_clip(
    data_root: Path | None,
    word: str,
    clip_idx: int,
    by_word: dict[str, list[str]],
    synth_bank: dict[str, np.ndarray],
) -> tuple[np.ndarray, str]:
    """Load a held-out GSC v2 test clip or synthetic fallback waveform."""
    if data_root is not None and word in by_word and by_word[word]:
        rel = by_word[word][clip_idx % len(by_word[word])]
        wav_path = data_root / "raw" / "speech_commands_v0.02" / rel
        if wav_path.is_file():
            wav_i16 = load_wav_int16_fixed(wav_path)
            return (
                wav_i16.astype(np.float32) * np.float32(1.0 / 32768.0),
                rel,
            )
    fallback_word = word if word in synth_bank else "tree"
    return synth_bank[fallback_word].copy(), f"synthetic:{fallback_word}"


def _mix_with_selected_noise(
    clean_wav: np.ndarray,
    noise_domain: str,
    snr_db: float,
    noise_bank: dict[str, np.ndarray],
    noise_manifest: dict[str, Any] | None,
    clip_idx: int,
) -> tuple[np.ndarray, str]:
    """Mix clean waveform with selected test noise partition at target SNR."""
    if noise_domain == "Clean":
        return clean_wav, "Clean (no noise)"

    selected_id: str | None = None
    if noise_manifest is not None:
        target_dom = (
            "gsc_test"
            if noise_domain == "In-Domain (GSC Test)"
            else "ood_demand"
        )
        ids = [
            str(e["noise_id"])
            for e in noise_manifest.get("entries", [])
            if e.get("partition") == "test" and e.get("domain") == target_dom
        ]
        if ids:
            selected_id = ids[clip_idx % len(ids)]

    if selected_id is None or selected_id not in noise_bank:
        keys = sorted(noise_bank.keys())
        selected_id = keys[clip_idx % len(keys)]

    noise_arr = noise_bank[selected_id]
    start = (clip_idx * 3200) % max(1, len(noise_arr))
    noise_slice = extract_noise_slice(noise_arr, start, CLIP_SAMPLES)
    mixed = mix_at_snr(clean_wav, noise_slice, snr_db=float(snr_db))
    return mixed, f"{selected_id} @ {snr_db:+.0f} dB"


def _render_scoreboard(
    result: FourModelInferenceResult,
    ground_truth: str | None,
) -> None:
    """Render the 4-model live prediction & latency scoreboard."""
    keys = list(result.results.keys())
    cols = st.columns(max(1, len(keys)))
    for col, key in zip(cols, keys, strict=True):
        slot = result.results[key]
        with col:
            with st.container(border=True):
                st.caption(f"{slot.display_name} • `{slot.device}`")
                if slot.error:
                    st.error(slot.error)
                    continue
                badge = ""
                if ground_truth is not None:
                    badge = " ✅" if slot.top_label == ground_truth else " ❌"
                st.markdown(f"### `{html.escape(slot.top_label)}`{badge}")
                m1, m2 = st.columns(2)
                m1.metric("Confidence", f"{slot.confidence * 100:.1f}%")
                m2.metric("Latency", f"{slot.latency_ms:.1f} ms")
                if slot.top_k:
                    for lbl, prob in slot.top_k:
                        st.progress(
                            min(max(float(prob), 0.0), 1.0),
                            text=f"{lbl}: {prob * 100:.1f}%",
                        )
                if slot.extra_note:
                    st.caption(slot.extra_note)


def main() -> None:
    """Run the Streamlit 4-Model On-Device Live Demo application."""
    st.set_page_config(
        page_title="4-Model On-Device Speech KWS Demo",
        layout="wide",
    )
    args = parse_demo_args()
    data_root = resolve_data_root(args.data_root)
    runs_root = resolve_runs_root(args.runs_root)

    st.title("Interpretable Speech Front-Ends — Live 4-Model On-Device Demo")
    st.caption(
        "Concurrent GMM-HMM + Mel-Conformer + SincNet-Conformer (sync) & "
        "Whisper-tiny 50-frame linear head (async) on Apple Silicon."
    )

    with st.sidebar:
        st.header("Demo Controls")
        include_linear = st.checkbox(
            "Include SincNet Linear-Init (Ablation)", value=False
        )
        include_whisper = st.checkbox(
            "Enable Model 4 (Whisper-tiny async)", value=True
        )
        vad_thresh = st.slider(
            "VAD RMS Threshold",
            min_value=0.001,
            max_value=0.05,
            value=float(DEFAULT_VAD_RMS_THRESHOLD),
            step=0.001,
            format="%.3f",
        )
        input_mode = st.radio(
            "Audio Input Source",
            options=(
                "Replay Test Clip + SNR Slider (Fallback)",
                "Live Microphone",
            ),
            index=0,
        )

    engine = get_four_model_engine(
        runs_root_str=str(runs_root) if runs_root else None,
        include_sincnet_linear=include_linear,
        include_whisper=include_whisper,
        mock_models=bool(args.mock_models),
    )
    by_word, noise_manifest = load_replay_index(
        str(data_root) if data_root else None
    )
    noise_bank = get_noise_bank_cached(
        str(data_root) if data_root else None, noise_manifest
    )
    synth_bank = build_synthetic_command_bank(SAMPLE_RATE)

    tab_arena, tab_snake, tab_figures = st.tabs(
        [
            "Live 4-Model Arena & Heatmaps",
            "Voice-Controlled Snake",
            "Publication Figures & Runbook",
        ]
    )

    with tab_arena:
        waveform: np.ndarray | None = None
        ground_truth: str | None = None
        clip_desc = ""

        if input_mode.startswith("Replay"):
            st.subheader("Classroom Fallback: Held-Out Test Clip + SNR Mixer")
            c_word, c_idx, c_dom, c_snr = st.columns([1.4, 0.9, 1.5, 1.5])
            all_words = list(CURATED_DEMO_WORDS) + [
                w for w in CLASSES_35 if w not in CURATED_DEMO_WORDS
            ]
            word = c_word.selectbox(
                "Target Command (Curated Minimal Pairs First)",
                options=all_words,
                index=0,
            )
            clip_idx = int(
                c_idx.number_input("Clip #", min_value=0, max_value=79, value=0)
            )
            noise_domain = c_dom.selectbox(
                "Noise Domain",
                options=(
                    "Clean",
                    "In-Domain (GSC Test)",
                    "OOD External (DEMAND)",
                ),
                index=0,
            )
            snr_db = float(
                c_snr.select_slider(
                    "SNR (dB)",
                    options=[20, 10, 5, 0, -5],
                    value=0,
                    disabled=(noise_domain == "Clean"),
                )
            )
            clean_wav, rel_label = _load_replay_clip(
                data_root, word, clip_idx, by_word, synth_bank
            )
            waveform, noise_label = _mix_with_selected_noise(
                clean_wav,
                noise_domain,
                snr_db,
                noise_bank,
                noise_manifest,
                clip_idx,
            )
            ground_truth = word
            clip_desc = f"`{rel_label}` • {noise_label}"
            st.audio(
                encode_wav_bytes(waveform, sample_rate=SAMPLE_RATE),
                format="audio/wav",
            )
        else:
            st.subheader("Live Microphone Capture (1.0 s Peak-Aligned)")
            audio_file = st.audio_input(
                'Record a command (try "tree" vs "three", "yes", "stop", "go")'
            )
            if audio_file is not None:
                raw_bytes = audio_file.getvalue()
                wav_mic, sr_mic = decode_wav_bytes(raw_bytes)
                waveform = wav_mic
                clip_desc = f"Live mic capture ({sr_mic} Hz → 16 kHz)"
            else:
                st.info(
                    "Click the microphone icon above to record a command, or "
                    "switch to Replay Test Clip + SNR Slider in the sidebar."
                )

        if waveform is not None:
            sr_in = SAMPLE_RATE
            res = engine.infer(
                waveform, sample_rate=sr_in, vad_threshold=vad_thresh
            )
            vad_badge = "ACTIVE" if res.vad_active else "QUIET (< VAD)"
            wh_txt = (
                f"{res.whisper_ms:.1f} ms"
                if res.whisper_ms is not None
                else "disabled"
            )
            st.markdown(
                f"**Clip:** {clip_desc} | **RMS:** `{res.rms_energy:.4f}` "
                f"(`{vad_badge}`) | **Models 1–3 Sync:** "
                f"`{res.total_sync_ms:.1f} ms` | **Whisper Async:** `{wh_txt}`"
            )
            _render_scoreboard(res, ground_truth=ground_truth)

            st.divider()
            st.subheader(
                "Live Acoustic Filterbank Heatmaps: Log-Mel vs. SincNet"
            )
            st.caption(
                "Dashed white line marks **4 kHz** (0.3–3.5 kHz vowel "
                "formants below vs. 4–8 kHz unvoiced fricatives like /θ/ in "
                '"three" above). SincNet filters are sorted low→high by '
                "learned center frequency."
            )
            h1, h2 = st.columns(2)
            with h1:
                if res.mel_heatmap is not None:
                    img_mel = render_heatmap_rgb(
                        res.mel_heatmap,
                        centers_hz=res.mel_centers_hz,
                        mark_4khz=True,
                    )
                    st.image(
                        img_mel,
                        caption="Fixed 80-Bin Log-Mel (50–8000 Hz, 101 frames)",
                        width="stretch",
                    )
                else:
                    st.info("Mel-Conformer front-end features unavailable.")
            with h2:
                if res.sincnet_heatmap is not None:
                    img_sinc = render_heatmap_rgb(
                        res.sincnet_heatmap,
                        centers_hz=res.sincnet_centers_hz,
                        mark_4khz=True,
                    )
                    st.image(
                        img_sinc,
                        caption=(
                            "Learned 80-Filter SincNet "
                            "(sorted by learned center Hz)"
                        ),
                        width="stretch",
                    )
                else:
                    st.info("SincNet-Conformer front-end features unavailable.")

    with tab_snake:
        st.subheader("Voice-Controlled Snake Driven by Any of the 4 Models")
        model_keys = list(engine.predictors.keys())
        chosen_key = st.selectbox(
            "Active Model Driving Snake",
            options=model_keys,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
            index=min(1, len(model_keys) - 1),
        )
        if "live_snake_ctrl" not in st.session_state:
            gate = CommandGate(
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                cooldown_ms=DEFAULT_COOLDOWN_MS,
                vad_rms_threshold=DEFAULT_VAD_RMS_THRESHOLD,
            )
            st.session_state["live_snake_ctrl"] = VoiceSnakeController(
                game=SnakeGame(seed=42),
                predictor=engine.predictors[chosen_key],
                gate=gate,
            )
        ctrl: VoiceSnakeController = st.session_state["live_snake_ctrl"]
        ctrl.set_predictor(engine.predictors[chosen_key])

        s_left, s_right = st.columns([1.1, 1.3])
        snake_state = ctrl.game.snapshot()
        with s_left:
            st.markdown(_render_snake_svg(snake_state), unsafe_allow_html=True)
            st.caption(
                f"Score: **{snake_state.score}** | "
                f"Steps: **{snake_state.step_count}** | "
                f"Running: **{snake_state.running}** | "
                f"Status: `{snake_state.status}`"
            )
        with s_right:
            st.markdown(
                "**Trigger a Voice Command (Replay Clip or Direct Step)**"
            )
            cmd_choice = st.selectbox(
                "Snake Replay Word", options=list(SNAKE_COMMANDS), index=0
            )
            b1, b2, b3 = st.columns(3)
            if b1.button("Run Replay Audio", key="snake_run_replay"):
                w_clip, _ = _load_replay_clip(
                    data_root, cmd_choice, 0, by_word, synth_bank
                )
                outcome = ctrl.process_input(
                    w_clip,
                    sample_rate=SAMPLE_RATE,
                    auto_step=True,
                    source="replay",
                )
                pred = outcome["prediction"]
                gate_dec = outcome["gate"]
                st.session_state["last_snake_msg"] = (
                    f"{MODEL_DISPLAY_NAMES.get(chosen_key, chosen_key)} → "
                    f"`{pred.raw_label}` "
                    f"({pred.confidence * 100:.1f}%, {gate_dec.reason})"
                )
            if b2.button("Step Tick", key="snake_step"):
                ctrl.tick()
            if b3.button("Reset Game", key="snake_reset"):
                ctrl.reset(seed=42)
            if "last_snake_msg" in st.session_state:
                st.info(st.session_state["last_snake_msg"])

    with tab_figures:
        st.subheader(
            "Generated Publication Figures (Dec 3 Slides & Dec 10 Report)"
        )
        fig_dir = REPO_ROOT / "figures" / "results"
        fig_items = [
            (
                "fig1_snr_robustness.png",
                "Fig 1 — SNR Degradation Curves (Models 1–4)",
            ),
            (
                "fig2_sincnet_filterbank_drift.png",
                "Fig 2 — SincNet Mel vs. Linear Filter Drift & JSD",
            ),
            (
                "fig3_minimal_pairs.png",
                'Fig 3 — Minimal-Pair Confusion ("tree" → "three")',
            ),
            (
                "fig4_exp3_probing.png",
                "Fig 4 — Exp 3 Layer-Wise Probing (PWCCA & Word/Speaker)",
            ),
            (
                "fig5_accuracy_vs_latency.png",
                "Fig 5 — On-Device Accuracy vs. Latency Pareto",
            ),
        ]
        found_any = False
        for fname, caption in fig_items:
            fpath = fig_dir / fname
            if fpath.is_file():
                found_any = True
                st.image(str(fpath), caption=caption, width="stretch")
        if not found_any:
            st.info(
                "Run `make figures` (`scripts/generate_figures.py`) to "
                "generate the 5 publication PNGs in `figures/results/`."
            )


if __name__ == "__main__":
    main()
