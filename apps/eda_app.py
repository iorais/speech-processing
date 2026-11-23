"""Interactive Streamlit GSC v2 & DEMAND dataset explorer and DSP inspector."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from speech_kws.data.constants import CLASSES_35, SAMPLE_RATE
from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.noise import (
    extract_noise_slice,
    load_noise_bank,
    mix_at_snr,
)
from speech_kws.data.ram_cache import load_wav_int16_fixed
from speech_kws.features import (
    extract_log_mel,
    extract_lpcc,
    extract_mfcc_39,
    extract_plp,
)
from speech_kws.viz import (
    plot_class_distribution,
    plot_minimal_pair_comparison,
    plot_noise_spectra,
    plot_snr_corruption_grid,
    plot_speaker_distribution,
)

DATA_ROOT = Path("data")
MANIFESTS_DIR = DATA_ROOT / "manifests"
GSC_DIR = DATA_ROOT / "raw" / "speech_commands_v0.02"

st.set_page_config(
    page_title="GSC v2 + DEMAND Speech EDA",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_data(show_spinner="Loading manifests...")
def load_manifests() -> tuple[pd.DataFrame, dict, pd.DataFrame, dict | None]:
    """Load GSC, noise, speaker-probe, and cached EDA summary manifests."""
    manifest_df = pd.read_csv(MANIFESTS_DIR / "gsc_v2_manifest.csv")
    with (MANIFESTS_DIR / "noise_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        noise_manifest = json.load(fh)
    probe_df = pd.read_csv(MANIFESTS_DIR / "speaker_probe_split.csv")
    eda_path = MANIFESTS_DIR / "eda_summary.json"
    eda_summary = (
        json.loads(eda_path.read_text(encoding="utf-8"))
        if eda_path.is_file()
        else None
    )
    return manifest_df, noise_manifest, probe_df, eda_summary


@st.cache_resource(show_spinner="Loading noise corpus...")
def get_noise_bank(noise_manifest_json: str) -> dict[str, np.ndarray]:
    """Load and cache noise corpus waveforms keyed by noise ID."""
    noise_manifest = json.loads(noise_manifest_json)
    return load_noise_bank(noise_manifest, data_root=DATA_ROOT)


def load_clip_f32(rel_path: str) -> np.ndarray:
    """Load a 1-second GSC WAV clip as normalized float32 samples."""
    return load_wav_int16_fixed(GSC_DIR / rel_path).astype(np.float32) / 32768.0


def plot_classical_feature_panel(wav: np.ndarray, label: str) -> plt.Figure:
    """Plot Log-Mel, MFCC-39, LPCC-16, and PLP-13 spectrograms for one clip."""
    feats = {
        "Log-Mel (80)": extract_log_mel(wav),
        "MFCC + Δ + ΔΔ (39)": extract_mfcc_39(wav, cmvn=True),
        "LPCC (16)": extract_lpcc(wav),
        "PLP (13)": extract_plp(wav),
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))
    for ax, (title, arr) in zip(axes.flat, feats.items(), strict=True):
        im = ax.imshow(arr.T, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(f'{title} — "{label}" (101 frames)')
        ax.set_xlabel("Frame (10 ms)")
        ax.set_ylabel("Channel")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def main() -> None:
    """Render the interactive Streamlit GSC v2 and DEMAND EDA explorer."""
    st.title("🎙️ Interpretable Speech Front-Ends — GSC v2 & DEMAND EDA")
    st.caption(
        "Speaker-disjoint corpus audit, minimal-pair acoustic inspection, "
        "and real-time SNR mixing over 16 kHz PCM waveforms."
    )

    if not (MANIFESTS_DIR / "gsc_v2_manifest.csv").is_file():
        st.error(
            "Manifests not found in `data/manifests/`. "
            "Run `uv run python scripts/download_data.py` and "
            "`uv run python scripts/build_manifests.py --build-cache` first."
        )
        return

    manifest_df, noise_manifest, probe_df, eda_summary = load_manifests()
    noise_bank = get_noise_bank(json.dumps(noise_manifest))
    audit = assert_speaker_disjoint(manifest_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Dataset & Split Audit",
            "🔍 Clip & Minimal-Pair Inspector",
            "🎚️ Interactive Noise & SNR Mixer",
            "🌊 Noise Corpus Spectra",
        ]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Utterances", f"{audit['total_clips']:,}")
        c2.metric("Unique Speakers", f"{audit['total_speakers']:,}")
        c3.metric("Split Speaker Overlap", "0 (Verified)")
        c4.metric(
            "Speaker-Probe Eligible (Test)",
            f"{probe_df['speaker_id'].nunique():,} spk",
            f"{len(probe_df):,} clips",
        )

        st.pyplot(plot_class_distribution(manifest_df))
        st.pyplot(plot_speaker_distribution(manifest_df, min_probe_clips=4))

        if eda_summary is not None:
            st.subheader("Audio Quality Audit Summary")
            q1, q2, q3 = st.columns(3)
            q1.metric(
                "Clips < 1.0 s (padded)",
                f"{eda_summary['shorter_than_1s_pct']:.2f}%",
            )
            q2.metric(
                "Median RMS Level", f"{eda_summary['rms_dbfs_median']:.1f} dBFS"
            )
            q3.metric(
                "Near-Clipping Rate", f"{eda_summary['near_clipping_pct']:.2f}%"
            )

    with tab2:
        st.subheader("Minimal-Pair & Classical Speech Representation Inspector")
        split_choice = st.selectbox("Split", ["test", "val", "train"], index=0)
        sub_split = manifest_df[manifest_df["split"] == split_choice]

        col_a, col_b = st.columns(2)
        with col_a:
            word_a = st.selectbox(
                "Word A", CLASSES_35, index=CLASSES_35.index("tree")
            )
            clips_a = sub_split[sub_split["word"] == word_a][
                "rel_path"
            ].tolist()
            clip_a = st.selectbox("Clip A", clips_a[:100])
            wav_a = load_clip_f32(clip_a)
            st.audio(wav_a, sample_rate=SAMPLE_RATE)

        with col_b:
            word_b = st.selectbox(
                "Word B", CLASSES_35, index=CLASSES_35.index("three")
            )
            clips_b = sub_split[sub_split["word"] == word_b][
                "rel_path"
            ].tolist()
            clip_b = st.selectbox("Clip B", clips_b[:100])
            wav_b = load_clip_f32(clip_b)
            st.audio(wav_b, sample_rate=SAMPLE_RATE)

        st.pyplot(
            plot_minimal_pair_comparison(
                wav_a, wav_b, word_a, word_b, sr=SAMPLE_RATE
            )
        )

        with st.expander(
            "Frame-Aligned Classical Features (101 Centered Frames)",
            expanded=False,
        ):
            target = st.radio(
                "Inspect clip",
                [f'"{word_a}" ({clip_a})', f'"{word_b}" ({clip_b})'],
            )
            chosen_wav = wav_a if target.startswith(f'"{word_a}"') else wav_b
            chosen_lbl = word_a if target.startswith(f'"{word_a}"') else word_b
            st.pyplot(plot_classical_feature_panel(chosen_wav, chosen_lbl))

    with tab3:
        st.subheader("Interactive SNR Noise Mixer")
        test_df = manifest_df[manifest_df["split"] == "test"]
        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            mix_word = st.selectbox(
                "Test Word",
                CLASSES_35,
                index=CLASSES_35.index("three"),
                key="mix_word",
            )
            mix_clip = st.selectbox(
                "Test Utterance",
                test_df[test_df["word"] == mix_word]["rel_path"].tolist()[:100],
            )
        with mcol2:
            noise_ids = [e["noise_id"] for e in noise_manifest["entries"]]
            default_nid = (
                "demand_straffic"
                if "demand_straffic" in noise_ids
                else noise_ids[0]
            )
            mix_noise_id = st.selectbox(
                "Noise Recording",
                noise_ids,
                index=noise_ids.index(default_nid),
            )
            offset_sec = st.slider(
                "Noise Offset (s)", min_value=0, max_value=30, value=0
            )
        with mcol3:
            snr_db = st.slider(
                "Target SNR (dB)", min_value=-5, max_value=25, value=0, step=1
            )

        clean_wav = load_clip_f32(mix_clip)
        noise_slice = extract_noise_slice(
            noise_bank[mix_noise_id], offset_sec * SAMPLE_RATE
        )
        noisy_wav = mix_at_snr(clean_wav, noise_slice, snr_db=float(snr_db))

        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown(f'**Clean "{mix_word}"**')
            st.audio(clean_wav, sample_rate=SAMPLE_RATE)
        with ac2:
            st.markdown(
                f'**Noisy "{mix_word}" + `{mix_noise_id}` @ {snr_db} dB SNR**'
            )
            peak = float(np.max(np.abs(noisy_wav)))
            play_wav = noisy_wav / peak if peak > 1.0 else noisy_wav
            st.audio(play_wav, sample_rate=SAMPLE_RATE)

        st.pyplot(
            plot_snr_corruption_grid(
                clean_wav,
                noise_slice,
                word_label=mix_word,
                noise_label=mix_noise_id,
                snr_levels=(None, 20.0, 10.0, float(snr_db), -5.0)
                if snr_db not in (20, 10, -5)
                else (None, 20.0, 10.0, 0.0, -5.0),
            )
        )

    with tab4:
        st.subheader("Noise Corpus Partitions & Power Spectra")
        st.dataframe(
            pd.DataFrame(noise_manifest["entries"])[
                [
                    "noise_id",
                    "partition",
                    "domain",
                    "duration_sec",
                    "sample_rate",
                    "path",
                ]
            ],
            width="stretch",
        )
        st.pyplot(
            plot_noise_spectra(noise_bank, noise_manifest, sr=SAMPLE_RATE)
        )

        preview_nid = st.selectbox(
            "Listen to 5-second noise sample",
            [e["noise_id"] for e in noise_manifest["entries"]],
        )
        sample_5s = extract_noise_slice(
            noise_bank[preview_nid], 0, length=5 * SAMPLE_RATE
        )
        st.audio(sample_5s, sample_rate=SAMPLE_RATE)


if __name__ == "__main__":
    main()
