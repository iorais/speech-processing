"""Concurrent 4-model on-device inference engine for live KWS demos.

Runs Models 1-3 (GMM-HMM, Mel-Conformer, SincNet-Conformer) synchronously for
low-latency responsiveness while dispatching Model 4 (Whisper-tiny) on a
non-blocking background thread, and extracts frequency-sorted Log-Mel vs.
SincNet activation heatmaps for side-by-side visualization.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES, SAMPLE_RATE
from speech_kws.demo.interfaces import (
    CommandPrediction,
    CommandPredictor,
    compute_rms,
    normalize_waveform,
)
from speech_kws.demo.predictors import (
    KWSAdapterPredictor,
    load_conformer_from_checkpoint,
    load_gmm_hmm_from_checkpoint,
    resolve_runs_root,
)
from speech_kws.models.frontends import SincNetFrontend, mel_scale_points
from speech_kws.utils.repro import get_device

CURATED_DEMO_WORDS: tuple[str, ...] = (
    "tree",
    "three",
    "yes",
    "no",
    "stop",
    "go",
    "up",
    "down",
    "left",
    "right",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "gmm_hmm": "1. GMM-HMM (MFCC-39)",
    "mel_conformer": "2. Mel-Conformer (Fixed DSP)",
    "sincnet_mel": "3. SincNet-Conformer (Mel-Init)",
    "sincnet_linear": "3b. SincNet-Conformer (Linear-Init)",
    "whisper_tiny": "4. Whisper-tiny (50f Linear)",
}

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


@dataclass(frozen=True)
class ModelSlotResult:
    """Single-model inference output for the 4-model live scoreboard."""

    model_key: str
    display_name: str
    device: str
    top_label: str
    confidence: float
    top_k: tuple[tuple[str, float], ...]
    latency_ms: float
    frontend_features: np.ndarray | None
    extra_note: str = ""
    error: str | None = None


@dataclass(frozen=True)
class FourModelInferenceResult:
    """Bundled inference output, latencies, and heatmaps across all models."""

    rms_energy: float
    vad_active: bool
    results: dict[str, ModelSlotResult]
    mel_heatmap: np.ndarray | None
    mel_centers_hz: np.ndarray | None
    sincnet_heatmap: np.ndarray | None
    sincnet_centers_hz: np.ndarray | None
    total_sync_ms: float
    whisper_ms: float | None


def _top_k_from_probs(
    probs: Mapping[str, float], k: int = 3
) -> tuple[tuple[str, float], ...]:
    items = sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    return tuple((str(lbl), float(p)) for lbl, p in items[:k])


def _extract_sincnet_sort_order(
    predictor: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (sort_indices, sorted_center_hz) for a SincNet predictor."""
    model = getattr(predictor, "model", None)
    frontend = getattr(model, "frontend", None)
    if not isinstance(frontend, SincNetFrontend):
        return None
    with torch.no_grad():
        f1_t, f2_t = frontend.get_cutoffs_hz()
        f1 = f1_t.detach().cpu().numpy().astype(np.float64)
        f2 = f2_t.detach().cpu().numpy().astype(np.float64)
    centers = 0.5 * (f1 + f2)
    order = np.argsort(centers)
    return order, centers[order]


def center_crop_on_peak(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    target_len: int = CLIP_SAMPLES,
) -> np.ndarray:
    """Align arbitrary-length live mic audio to 1.0 s around peak energy."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1, dtype=np.float32)
    if wav.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        wav = normalize_waveform(
            wav,
            target_len=max(1, int(round(len(wav) * SAMPLE_RATE / sample_rate))),
            sample_rate=sample_rate,
            target_sample_rate=SAMPLE_RATE,
        )
    n = len(wav)
    if n <= target_len:
        return normalize_waveform(
            wav, target_len=target_len, sample_rate=SAMPLE_RATE
        )
    # Find the 1.0 s window with maximum energy so spoken word is centered.
    sq = np.square(wav, dtype=np.float64)
    cumsum = np.concatenate(([0.0], np.cumsum(sq)))
    window_energy = cumsum[target_len:] - cumsum[:-target_len]
    best_start = int(np.argmax(window_energy))
    seg = wav[best_start : best_start + target_len]
    return np.ascontiguousarray(seg, dtype=np.float32)


def render_heatmap_rgb(
    matrix_ft: np.ndarray,
    centers_hz: np.ndarray | None = None,
    mark_4khz: bool = True,
) -> np.ndarray:
    """Convert a (F, T) activation matrix to a viridis RGB uint8 image.

    Flips the frequency axis so low frequencies sit at the bottom and 8 kHz
    sits at the top, optionally drawing a thin marker line at 4 kHz to
    highlight the high-frequency fricative band ("tree" vs. "three").
    """
    arr = np.asarray(matrix_ft, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(arr, 2))
    hi = float(np.percentile(arr, 98))
    if hi - lo < 1e-6:
        norm = np.zeros_like(arr, dtype=np.float32)
    else:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    # Flip vertically so row 0 = highest frequency, last row = lowest frequency.
    norm_flipped = norm[::-1, :]
    scaled = norm_flipped * (len(_VIRIDIS_STOPS) - 1)
    idx_lo = np.floor(scaled).astype(np.int32)
    idx_hi = np.minimum(idx_lo + 1, len(_VIRIDIS_STOPS) - 1)
    frac = (scaled - idx_lo)[..., None]
    rgb = (1.0 - frac) * _VIRIDIS_STOPS[idx_lo] + frac * _VIRIDIS_STOPS[idx_hi]
    img = np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    if mark_4khz and centers_hz is not None and len(centers_hz) == arr.shape[0]:
        idx_4k = int(np.argmin(np.abs(np.asarray(centers_hz) - 4000.0)))
        row_img = (arr.shape[0] - 1) - idx_4k
        if 0 <= row_img < img.shape[0]:
            # Subtle bright dashed horizontal line at 4 kHz boundary
            for col in range(0, img.shape[1], 4):
                img[row_img, col : min(col + 2, img.shape[1])] = (248, 250, 252)
    return img


def load_whisper_linear_predictor(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> KWSAdapterPredictor:
    """Load trained Whisper-tiny 50-frame linear head as CommandPredictor."""
    from transformers import WhisperModel, WhisperProcessor

    from speech_kws.models.whisper_kws import (
        WhisperEncoderLinearHead,
        WhisperLinearHeadAdapter,
    )

    ckpt_p = Path(checkpoint_path)
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    model_id = str(cfg["model"]["model_id"])
    active_frames = int(payload.get("active_frames", 50))
    hidden_size = int(payload.get("hidden_size", 384))
    num_classes = int(payload.get("num_classes", len(CLASSES_35)))

    resolved_dev = (
        device if isinstance(device, torch.device) else get_device(device)
    )
    processor = WhisperProcessor.from_pretrained(model_id)
    encoder = WhisperModel.from_pretrained(model_id).get_encoder()
    head = WhisperEncoderLinearHead(
        hidden_size=hidden_size,
        num_classes=num_classes,
        active_frames=active_frames,
    )
    head.load_state_dict(payload["head_state_dict"], strict=True)
    adapter = WhisperLinearHeadAdapter(
        processor=processor,
        encoder=encoder,
        head=head,
        device=resolved_dev,
        protocol="35class",
        name="whisper_tiny_linear",
        batch_size=1,
    )
    return KWSAdapterPredictor(
        adapter=adapter,
        class_names=CLASSES_35,
        name=MODEL_DISPLAY_NAMES["whisper_tiny"],
    )


def discover_four_model_checkpoints(
    runs_root: str | Path | None = None,
) -> dict[str, Path]:
    """Find latest checkpoint paths for Models 1-4 (plus Linear-init)."""
    root = resolve_runs_root(runs_root)
    if root is None or not root.is_dir():
        return {}

    patterns: dict[str, tuple[str, ...]] = {
        "gmm_hmm": ("gmm_hmm_*/checkpoints/gmm_hmm.pkl", "gmm_hmm_*/*.pkl"),
        "mel_conformer": ("mel_conformer_*/checkpoints/best.pt",),
        "sincnet_mel": ("sincnet_conformer_mel_*/checkpoints/best.pt",),
        "sincnet_linear": ("sincnet_conformer_linear_*/checkpoints/best.pt",),
        "whisper_tiny": ("whisper_tiny_*/checkpoints/best.pt",),
    }
    found: dict[str, Path] = {}
    for key, globs in patterns.items():
        matches: list[Path] = []
        for pat in globs:
            matches.extend(p for p in root.glob(pat) if p.is_file())
        if matches:
            matches.sort(key=lambda p: str(p))
            found[key] = matches[-1]
    return found


class FourModelEngine:
    """Concurrent inference engine running Models 1-3 sync + Whisper async."""

    def __init__(
        self,
        predictors: Mapping[str, CommandPredictor],
        *,
        device_labels: Mapping[str, str] | None = None,
        async_keys: tuple[str, ...] = ("whisper_tiny",),
    ) -> None:
        self.predictors: dict[str, CommandPredictor] = dict(predictors)
        self.device_labels: dict[str, str] = dict(device_labels or {})
        self.async_keys = set(async_keys)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="whisper-async"
        )
        self._warmed_up = False

    @classmethod
    def from_runs_root(
        cls,
        runs_root: str | Path | None = None,
        *,
        device: str = "auto",
        include_sincnet_linear: bool = False,
        include_whisper: bool = True,
    ) -> FourModelEngine:
        """Load latest checkpoints for Models 1-4 and warm up MPS/CPU."""
        ckpts = discover_four_model_checkpoints(runs_root)
        target_dev = get_device(device)
        predictors: dict[str, CommandPredictor] = {}
        dev_labels: dict[str, str] = {}

        if "gmm_hmm" in ckpts:
            predictors["gmm_hmm"] = load_gmm_hmm_from_checkpoint(
                ckpts["gmm_hmm"]
            )
            dev_labels["gmm_hmm"] = "cpu"

        for key in ("mel_conformer", "sincnet_mel", "sincnet_linear"):
            if key == "sincnet_linear" and not include_sincnet_linear:
                continue
            if key in ckpts:
                predictors[key] = load_conformer_from_checkpoint(
                    ckpts[key],
                    device=target_dev,
                    name=MODEL_DISPLAY_NAMES[key],
                )
                dev_labels[key] = str(target_dev)

        if include_whisper and "whisper_tiny" in ckpts:
            predictors["whisper_tiny"] = load_whisper_linear_predictor(
                ckpts["whisper_tiny"], device=target_dev
            )
            dev_labels["whisper_tiny"] = str(target_dev)

        engine = cls(predictors=predictors, device_labels=dev_labels)
        engine.warmup()
        return engine

    def warmup(self) -> dict[str, float]:
        """Run one dummy 1.0 s forward pass per model to precompile MPS ops."""
        dummy = np.zeros(CLIP_SAMPLES, dtype=np.float32)
        dummy[::100] = 0.01
        timings: dict[str, float] = {}
        for key, predictor in self.predictors.items():
            t0 = time.perf_counter()
            try:
                _ = predictor.predict(dummy, sample_rate=SAMPLE_RATE)
            except Exception:
                pass
            timings[key] = (time.perf_counter() - t0) * 1000.0
        self._warmed_up = True
        return timings

    def _run_one(
        self, key: str, predictor: CommandPredictor, wav: np.ndarray
    ) -> ModelSlotResult:
        display = MODEL_DISPLAY_NAMES.get(key, getattr(predictor, "name", key))
        dev_label = self.device_labels.get(key, "cpu")
        t0 = time.perf_counter()
        try:
            pred: CommandPrediction = predictor.predict(
                wav, sample_rate=SAMPLE_RATE
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            top_label = pred.raw_label or pred.command or "—"
            top_k = _top_k_from_probs(pred.probs, k=3)
            note = (
                "30 s padded encoder (async)"
                if key == "whisper_tiny"
                else getattr(pred, "frontend_name", "")
            )
            return ModelSlotResult(
                model_key=key,
                display_name=display,
                device=dev_label,
                top_label=top_label,
                confidence=float(pred.confidence),
                top_k=top_k,
                latency_ms=float(wall_ms),
                frontend_features=pred.frontend_features,
                extra_note=note,
            )
        except Exception as exc:  # pragma: no cover - defensive UI guard
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return ModelSlotResult(
                model_key=key,
                display_name=display,
                device=dev_label,
                top_label="ERROR",
                confidence=0.0,
                top_k=(),
                latency_ms=float(wall_ms),
                frontend_features=None,
                error=str(exc),
            )

    def infer(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
        vad_threshold: float = 0.008,
        whisper_timeout_sec: float = 30.0,
    ) -> FourModelInferenceResult:
        """Run Models 1-3 synchronously and Whisper asynchronously on audio."""
        wav = center_crop_on_peak(waveform, sample_rate=sample_rate)
        energy = float(compute_rms(wav))
        vad_ok = energy >= float(vad_threshold)

        async_futures: dict[str, Future[ModelSlotResult]] = {}
        for key, pred in self.predictors.items():
            if key in self.async_keys:
                async_futures[key] = self._executor.submit(
                    self._run_one, key, pred, wav
                )

        sync_start = time.perf_counter()
        results: dict[str, ModelSlotResult] = {}
        for key, pred in self.predictors.items():
            if key in self.async_keys:
                continue
            results[key] = self._run_one(key, pred, wav)
        total_sync_ms = (time.perf_counter() - sync_start) * 1000.0

        whisper_ms: float | None = None
        for key, fut in async_futures.items():
            slot = fut.result(timeout=whisper_timeout_sec)
            results[key] = slot
            if key == "whisper_tiny":
                whisper_ms = slot.latency_ms

        mel_hm: np.ndarray | None = None
        mel_hz: np.ndarray | None = None
        if (
            "mel_conformer" in results
            and results["mel_conformer"].frontend_features is not None
        ):
            fe_mel = results["mel_conformer"].frontend_features
            if fe_mel.ndim == 2:
                mel_hm = np.ascontiguousarray(fe_mel.T, dtype=np.float32)
                mel_hz = mel_scale_points(
                    n_filters=mel_hm.shape[0], f_min=50.0, f_max=8000.0
                )

        sinc_hm: np.ndarray | None = None
        sinc_hz: np.ndarray | None = None
        sinc_key = (
            "sincnet_mel"
            if "sincnet_mel" in results
            else ("sincnet_linear" if "sincnet_linear" in results else None)
        )
        if sinc_key is not None:
            fe_sinc = results[sinc_key].frontend_features
            if fe_sinc is not None and fe_sinc.ndim == 2:
                raw_ft = np.ascontiguousarray(fe_sinc.T, dtype=np.float32)
                sort_info = _extract_sincnet_sort_order(
                    self.predictors[sinc_key]
                )
                if (
                    sort_info is not None
                    and len(sort_info[0]) == raw_ft.shape[0]
                ):
                    order, centers = sort_info
                    sinc_hm = np.ascontiguousarray(
                        raw_ft[order], dtype=np.float32
                    )
                    sinc_hz = centers
                else:
                    sinc_hm = raw_ft
                    sinc_hz = np.linspace(50.0, 7950.0, raw_ft.shape[0])

        return FourModelInferenceResult(
            rms_energy=energy,
            vad_active=vad_ok,
            results=results,
            mel_heatmap=mel_hm,
            mel_centers_hz=mel_hz,
            sincnet_heatmap=sinc_hm,
            sincnet_centers_hz=sinc_hz,
            total_sync_ms=float(total_sync_ms),
            whisper_ms=whisper_ms,
        )

    def close(self) -> None:
        """Shut down the background Whisper worker thread."""
        self._executor.shutdown(wait=False)
