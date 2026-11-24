"""Front-end adapters, KWS predictors, DSP baseline, and checkpoint tools."""

from __future__ import annotations

import inspect
import os
import pickle
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from speech_kws.data.constants import (
    CLASSES_12,
    CLASSES_35,
    CLIP_SAMPLES,
    SAMPLE_RATE,
)
from speech_kws.demo.interfaces import (
    SNAKE_COMMANDS,
    AcousticFrontend,
    CommandPrediction,
    FeatureClassifier,
    normalize_waveform,
    softmax_probs,
)
from speech_kws.eval.runner import KWSModelAdapter
from speech_kws.features import (
    extract_log_mel,
    extract_lpcc,
    extract_mfcc_39,
    extract_plp,
)
from speech_kws.models import ConformerKWS, LogMelFrontend, SincNetFrontend
from speech_kws.utils.config import load_config

TEMPLATE_WORDS: tuple[str, ...] = (*SNAKE_COMMANDS, "tree")


def _as_simulated_prediction(
    command_text: str,
    *,
    model_name: str,
    frontend_name: str,
    class_names: Sequence[str],
    confidence: float = 0.99,
) -> CommandPrediction:
    """Build a CommandPrediction for explicit simulated text input."""
    raw = command_text.strip().lower()
    cmd = raw if raw in SNAKE_COMMANDS else None
    labels = tuple(class_names) if class_names else SNAKE_COMMANDS
    n_labels = len(labels)
    if raw in labels and n_labels > 1:
        rest = max(0.0, 1.0 - confidence) / (n_labels - 1)
        probs = {lbl: (confidence if lbl == raw else rest) for lbl in labels}
    elif raw in labels:
        probs = {raw: 1.0}
    else:
        even = 1.0 / max(1, n_labels)
        probs = {lbl: even for lbl in labels}
    return CommandPrediction(
        command=cmd,
        raw_label=raw or None,
        confidence=confidence if cmd is not None else 0.0,
        probs=probs,
        latency_ms=0.05,
        frontend_features=None,
        model_name=model_name,
        frontend_name=frontend_name,
        reason="accepted" if cmd is not None else "non_command",
    )


def _target_len_for_rate(sample_rate: int) -> int:
    """Return 1-second target sample count for an arbitrary sample rate."""
    return max(1, int(round(CLIP_SAMPLES * sample_rate / SAMPLE_RATE)))


class CallableFrontendAdapter:
    """Wrap classical feature callables into the AcousticFrontend protocol."""

    def __init__(
        self,
        fn: Callable[..., np.ndarray],
        name: str,
        sample_rate: int = SAMPLE_RATE,
        **kwargs: Any,
    ) -> None:
        self.fn = fn
        self.name = name
        self.sample_rate = int(sample_rate)
        self._kwargs = dict(kwargs)
        sig = inspect.signature(fn)
        params = sig.parameters
        self._accepts_sample_rate = "sample_rate" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """Extract normalized (T, D) float32 features using the wrapped fn."""
        wav = normalize_waveform(
            waveform,
            target_len=_target_len_for_rate(self.sample_rate),
            sample_rate=self.sample_rate,
            target_sample_rate=self.sample_rate,
        )
        if self._accepts_sample_rate:
            feats = self.fn(wav, sample_rate=self.sample_rate, **self._kwargs)
        else:
            feats = self.fn(wav, **self._kwargs)
        arr = np.asarray(feats, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.ascontiguousarray(arr, dtype=np.float32)


class TorchFrontendAdapter:
    """Wrap a PyTorch nn.Module front-end into the AcousticFrontend protocol."""

    def __init__(
        self,
        module: nn.Module,
        name: str | None = None,
        sample_rate: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.module = module
        self.module.eval()
        self.name = name or type(module).__name__
        inferred_sr = getattr(module, "sample_rate", None)
        if inferred_sr is None:
            melspec = getattr(module, "melspec", None)
            inferred_sr = getattr(melspec, "sample_rate", SAMPLE_RATE)
        self.sample_rate = int(
            sample_rate if sample_rate is not None else inferred_sr
        )
        if device is not None:
            self.device = torch.device(device)
        else:
            first_tensor = next(
                (p for p in module.parameters()),
                next((b for b in module.buffers()), None),
            )
            self.device = (
                first_tensor.device
                if first_tensor is not None
                else torch.device("cpu")
            )

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """Extract normalized (T, D) float32 features via PyTorch forward."""
        wav = normalize_waveform(
            waveform,
            target_len=_target_len_for_rate(self.sample_rate),
            sample_rate=self.sample_rate,
            target_sample_rate=self.sample_rate,
        )
        tensor = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.module(tensor)
        arr = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.ascontiguousarray(arr, dtype=np.float32)


class MockFrontend:
    """Deterministic pure-NumPy spectral front-end without Torch/librosa."""

    def __init__(
        self,
        n_bins: int = 80,
        n_frames: int = 101,
        name: str = "mock_frontend",
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.n_bins = int(n_bins)
        self.n_frames = int(n_frames)
        self.name = name
        self.sample_rate = int(sample_rate)

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """Compute (n_frames, n_bins) float32 log-FFT spectrogram."""
        wav = normalize_waveform(
            waveform,
            target_len=_target_len_for_rate(self.sample_rate),
            sample_rate=self.sample_rate,
            target_sample_rate=self.sample_rate,
        )
        win_len = 400
        hop = 160
        pad = win_len // 2
        padded = np.pad(wav, (pad, pad), mode="reflect")
        window = np.hanning(win_len).astype(np.float32)
        n_raw = 1 + (len(padded) - win_len) // hop
        starts = np.arange(n_raw) * hop
        idx = starts[:, None] + np.arange(win_len)[None, :]
        frames = padded[idx] * window[None, :]
        spec = np.abs(np.fft.rfft(frames, n=256, axis=-1)) ** 2
        n_freq = spec.shape[1]
        edges = np.linspace(0, n_freq, self.n_bins + 1, dtype=int)
        binned = np.zeros((n_raw, self.n_bins), dtype=np.float32)
        for b in range(self.n_bins):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            binned[:, b] = np.mean(spec[:, lo:hi], axis=1)
        log_spec = np.log(np.maximum(binned, 0.0) + 1e-6)
        if n_raw != self.n_frames:
            row_idx = np.linspace(0, n_raw - 1, self.n_frames).astype(int)
            log_spec = log_spec[row_idx]
        return np.ascontiguousarray(log_spec, dtype=np.float32)


class DeterministicCommandPredictor:
    """Zero-dependency deterministic predictor for tests and UI simulation."""

    def __init__(
        self,
        scripted_commands: Sequence[str] | None = None,
        *,
        default_command: str = "go",
        confidence: float = 0.95,
        latency_ms: float = 1.0,
        error_rate: float = 0.0,
        seed: int = 0,
        name: str = "deterministic",
        frontend: AcousticFrontend | None = None,
        class_names: Sequence[str] = SNAKE_COMMANDS,
    ) -> None:
        self._script = [c.lower() for c in (scripted_commands or [])]
        self._cursor = 0
        self.default_command = default_command.lower()
        self.confidence = float(confidence)
        self.latency_ms = float(latency_ms)
        self.error_rate = float(error_rate)
        self._rng = random.Random(seed)
        self.name = name
        self.frontend: AcousticFrontend = frontend or MockFrontend()
        self.frontend_name = self.frontend.name
        self.class_names = tuple(class_names)

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Predict deterministically from text command or waveform."""
        if isinstance(audio_or_cmd, str):
            return _as_simulated_prediction(
                audio_or_cmd,
                model_name=self.name,
                frontend_name=self.frontend_name,
                class_names=self.class_names,
                confidence=self.confidence,
            )

        wav = normalize_waveform(
            audio_or_cmd,
            target_len=_target_len_for_rate(self.frontend.sample_rate),
            sample_rate=sample_rate,
            target_sample_rate=self.frontend.sample_rate,
        )
        feats = self.frontend.extract(wav)
        if self._script:
            raw_label = self._script[self._cursor % len(self._script)]
            self._cursor += 1
        else:
            raw_label = self.default_command

        if self.error_rate > 0.0 and self._rng.random() < self.error_rate:
            alts = [c for c in SNAKE_COMMANDS if c != raw_label]
            if alts:
                raw_label = self._rng.choice(alts)

        cmd = raw_label if raw_label in SNAKE_COMMANDS else None
        n_cls = max(1, len(self.class_names))
        rest = max(0.0, 1.0 - self.confidence) / max(1, n_cls - 1)
        probs = {
            c: (self.confidence if c == raw_label else rest)
            for c in self.class_names
        }
        return CommandPrediction(
            command=cmd,
            raw_label=raw_label,
            confidence=self.confidence,
            probs=probs,
            latency_ms=self.latency_ms,
            frontend_features=feats,
            model_name=self.name,
            frontend_name=self.frontend_name,
            reason="accepted" if cmd is not None else "non_command",
        )


MockCommandPredictor = DeterministicCommandPredictor


class ComposedFrontendModelPredictor:
    """Predictor composing any AcousticFrontend with any FeatureClassifier."""

    def __init__(
        self,
        frontend: AcousticFrontend,
        classifier: FeatureClassifier,
        *,
        name: str | None = None,
    ) -> None:
        self.frontend = frontend
        self.classifier = classifier
        self.name = name or f"{classifier.name} ({frontend.name})"
        self.frontend_name = frontend.name
        self.class_names = tuple(classifier.class_names)

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Extract front-end features and classify via FeatureClassifier."""
        if isinstance(audio_or_cmd, str):
            return _as_simulated_prediction(
                audio_or_cmd,
                model_name=self.name,
                frontend_name=self.frontend_name,
                class_names=self.class_names,
            )

        t0 = time.perf_counter()
        wav = normalize_waveform(
            audio_or_cmd,
            target_len=_target_len_for_rate(self.frontend.sample_rate),
            sample_rate=sample_rate,
            target_sample_rate=self.frontend.sample_rate,
        )
        feats = self.frontend.extract(wav)
        logits = np.asarray(
            self.classifier.predict_logits_from_features(feats),
            dtype=np.float32,
        )
        if logits.ndim == 2:
            logits = logits[0]
        raw_label, conf, probs = softmax_probs(logits, self.class_names)
        cmd = raw_label if raw_label in SNAKE_COMMANDS else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CommandPrediction(
            command=cmd,
            raw_label=raw_label,
            confidence=conf,
            probs=probs,
            latency_ms=latency_ms,
            frontend_features=feats,
            model_name=self.name,
            frontend_name=self.frontend_name,
            reason="accepted" if cmd is not None else "non_command",
        )


class ConformerKWSPredictor:
    """Predictor wrapping a ConformerKWS model (LogMel or SincNet front-end)."""

    def __init__(
        self,
        model: ConformerKWS,
        class_names: Sequence[str] = CLASSES_35,
        *,
        name: str = "conformer_kws",
        frontend_name: str | None = None,
        device: str | torch.device | None = None,
        checkpoint_loaded: bool = False,
    ) -> None:
        self.model = model
        self.model.eval()
        self.class_names = tuple(class_names)
        self.name = name
        self.checkpoint_loaded = checkpoint_loaded
        if frontend_name is not None:
            self.frontend_name = frontend_name
        elif isinstance(model.frontend, LogMelFrontend):
            self.frontend_name = "Log-Mel (80)"
        elif isinstance(model.frontend, SincNetFrontend):
            self.frontend_name = f"SincNet ({model.frontend.init_mode})"
        else:
            self.frontend_name = type(model.frontend).__name__

        if device is not None:
            self.device = torch.device(device)
        else:
            first_p = next(model.parameters(), None)
            self.device = (
                first_p.device if first_p is not None else torch.device("cpu")
            )
        self.model.to(self.device)

    @classmethod
    def from_frontend(
        cls,
        frontend_module: nn.Module,
        *,
        num_classes: int = len(CLASSES_35),
        class_names: Sequence[str] = CLASSES_35,
        name: str = "conformer_kws",
        device: str | torch.device = "cpu",
    ) -> ConformerKWSPredictor:
        """Construct a ConformerKWSPredictor directly from a PyTorch module."""
        model = ConformerKWS(frontend=frontend_module, num_classes=num_classes)
        return cls(
            model=model,
            class_names=class_names,
            name=name,
            device=device,
            checkpoint_loaded=False,
        )

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Run ConformerKWS inference and map full-vocab label to Snake."""
        if isinstance(audio_or_cmd, str):
            return _as_simulated_prediction(
                audio_or_cmd,
                model_name=self.name,
                frontend_name=self.frontend_name,
                class_names=self.class_names,
            )

        t0 = time.perf_counter()
        frontend_sr = (
            getattr(self.model.frontend, "sample_rate", None)
            or getattr(
                getattr(self.model.frontend, "melspec", None),
                "sample_rate",
                SAMPLE_RATE,
            )
            or SAMPLE_RATE
        )
        target_sr = int(frontend_sr)
        wav = normalize_waveform(
            audio_or_cmd,
            target_len=_target_len_for_rate(target_sr),
            sample_rate=sample_rate,
            target_sample_rate=target_sr,
        )
        tensor = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            feats = self.model.frontend(tensor)
            x = self.model.input_norm(feats)
            x = self.model.pos_enc(x)
            lengths = torch.full(
                (x.size(0),),
                x.size(1),
                dtype=torch.long,
                device=x.device,
            )
            encoded, _ = self.model.conformer(x, lengths)
            logits = self.model.classifier(encoded.mean(dim=1))

        feats_np = np.ascontiguousarray(
            feats.squeeze(0).detach().cpu().numpy(), dtype=np.float32
        )
        logits_np = logits.squeeze(0).detach().cpu().numpy().astype(np.float32)
        raw_label, conf, probs = softmax_probs(logits_np, self.class_names)
        cmd = raw_label if raw_label in SNAKE_COMMANDS else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CommandPrediction(
            command=cmd,
            raw_label=raw_label,
            confidence=conf,
            probs=probs,
            latency_ms=latency_ms,
            frontend_features=feats_np,
            model_name=self.name,
            frontend_name=self.frontend_name,
            reason="accepted" if cmd is not None else "non_command",
        )


class KWSAdapterPredictor:
    """Wrap any KWSModelAdapter (e.g. GMM-HMM or eval wrapper) as predictor."""

    def __init__(
        self,
        adapter: KWSModelAdapter,
        class_names: Sequence[str] = CLASSES_35,
        *,
        frontend: AcousticFrontend | None = None,
        name: str | None = None,
    ) -> None:
        self.adapter = adapter
        self.class_names = tuple(class_names)
        self.frontend = frontend
        self.name = name or adapter.name
        self.frontend_name = (
            frontend.name if frontend is not None else adapter.protocol
        )

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Predict logits via KWSModelAdapter and project onto Snake cmds."""
        if isinstance(audio_or_cmd, str):
            return _as_simulated_prediction(
                audio_or_cmd,
                model_name=self.name,
                frontend_name=self.frontend_name,
                class_names=self.class_names,
            )

        t0 = time.perf_counter()
        wav = normalize_waveform(audio_or_cmd, sample_rate=sample_rate)
        if self.frontend is not None:
            fe_wav = (
                wav
                if self.frontend.sample_rate == SAMPLE_RATE
                else normalize_waveform(
                    audio_or_cmd,
                    target_len=_target_len_for_rate(self.frontend.sample_rate),
                    sample_rate=sample_rate,
                    target_sample_rate=self.frontend.sample_rate,
                )
            )
            feats = self.frontend.extract(fe_wav)
        else:
            feats = None
        logits = np.asarray(
            self.adapter.predict_logits(wav[None, :]), dtype=np.float32
        )
        logits_1d = logits[0] if logits.ndim == 2 else logits
        raw_label, conf, probs = softmax_probs(logits_1d, self.class_names)
        cmd = raw_label if raw_label in SNAKE_COMMANDS else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CommandPrediction(
            command=cmd,
            raw_label=raw_label,
            confidence=conf,
            probs=probs,
            latency_ms=latency_ms,
            frontend_features=feats,
            model_name=self.name,
            frontend_name=self.frontend_name,
            reason="accepted" if cmd is not None else "non_command",
        )


def _envelope_window(
    t: np.ndarray, start_s: float, end_s: float, fade_s: float = 0.03
) -> np.ndarray:
    """Create a smooth raised-cosine temporal envelope on [start_s, end_s]."""
    env = np.zeros_like(t, dtype=np.float64)
    active = (t >= start_s) & (t <= end_s)
    env[active] = 1.0
    rise = (t >= start_s) & (t < start_s + fade_s)
    fall = (t > end_s - fade_s) & (t <= end_s)
    if np.any(rise):
        env[rise] = 0.5 * (
            1.0 - np.cos(np.pi * (t[rise] - start_s) / max(fade_s, 1e-6))
        )
    if np.any(fall):
        env[fall] = 0.5 * (
            1.0 - np.cos(np.pi * (end_s - t[fall]) / max(fade_s, 1e-6))
        )
    return env


def _bandlimited_noise(
    rng: np.random.Generator,
    n_samples: int,
    sample_rate: int,
    f_lo: float,
    f_hi: float,
) -> np.ndarray:
    """Generate deterministic bandpass noise via FFT masking."""
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    spec[~mask] = 0.0
    filtered = np.fft.irfft(spec, n=n_samples)
    peak = float(np.max(np.abs(filtered)))
    return filtered / max(peak, 1e-6)


def synthesize_command_waveform(
    word: str,
    sample_rate: int = SAMPLE_RATE,
    duration_sec: float = 1.0,
) -> np.ndarray:
    """Synthesize a deterministic, acoustically distinct 16 kHz word clip.

    Generates separable time-frequency trajectories for the 6 Snake commands
    (``up``, ``down``, ``left``, ``right``, ``stop``, ``go``) plus OOV
    distractor ``tree``.
    """
    w = word.strip().lower()
    if w not in TEMPLATE_WORDS:
        raise ValueError(
            f"Unsupported synthetic word {word!r}; expected {TEMPLATE_WORDS}."
        )
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(
        sum(ord(ch) * (i + 1) for i, ch in enumerate(w))
    )

    if w == "up":
        # Rising chirp 220 -> 1300 Hz over mid-late window
        freq = 220.0 + 1080.0 * np.clip((t - 0.22) / 0.60, 0.0, 1.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        sig = (
            0.55 * np.sin(phase) + 0.30 * np.sin(2.0 * phase)
        ) * _envelope_window(t, 0.22, 0.85)
    elif w == "down":
        # Falling chirp 1650 -> 170 Hz over early-mid window
        freq = 1650.0 - 1480.0 * np.clip((t - 0.10) / 0.62, 0.0, 1.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        sig = (
            0.55 * np.sin(phase) + 0.28 * np.sin(1.5 * phase)
        ) * _envelope_window(t, 0.10, 0.74)
    elif w == "left":
        # Dual-burst with distinct silent gap [0.32s, 0.54s]
        b1 = (
            0.5 * np.sin(2.0 * np.pi * 420.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 1350.0 * t)
        ) * _envelope_window(t, 0.08, 0.32)
        b2 = (
            0.45 * np.sin(2.0 * np.pi * 920.0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 2700.0 * t)
        ) * _envelope_window(t, 0.54, 0.86)
        sig = b1 + b2
    elif w == "right":
        # Sustained mid-band multi-formant tone across [0.16s, 0.84s]
        sig = (
            0.45 * np.sin(2.0 * np.pi * 520.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 1580.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 2380.0 * t)
        ) * _envelope_window(t, 0.16, 0.84)
    elif w == "stop":
        # High-frequency fricative onset + pause + mid-band plosive coda
        fric = _bandlimited_noise(rng, n_samples, sample_rate, 3600.0, 7200.0)
        onset = 0.55 * fric * _envelope_window(t, 0.06, 0.28, fade_s=0.02)
        coda = (
            0.5 * np.sin(2.0 * np.pi * 680.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 1850.0 * t)
        ) * _envelope_window(t, 0.46, 0.68, fade_s=0.02)
        sig = onset + coda
    elif w == "go":
        # Late low-frequency harmonic vowel [0.42s, 0.90s]
        sig = (
            0.55 * np.sin(2.0 * np.pi * 165.0 * t)
            + 0.40 * np.sin(2.0 * np.pi * 495.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 825.0 * t)
        ) * _envelope_window(t, 0.42, 0.90)
    else:
        # "tree": dense high affricate + high front-vowel formant tail
        affr = _bandlimited_noise(rng, n_samples, sample_rate, 4400.0, 7600.0)
        part1 = 0.55 * affr * _envelope_window(t, 0.05, 0.36, fade_s=0.02)
        part2 = (
            0.35 * np.sin(2.0 * np.pi * 310.0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 2750.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 3650.0 * t)
        ) * _envelope_window(t, 0.36, 0.86)
        sig = part1 + part2

    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig = 0.5 * (sig / peak)
    return np.ascontiguousarray(sig, dtype=np.float32)


def build_synthetic_command_bank(
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, np.ndarray]:
    """Build built-in 1-second synthetic waveforms for commands plus 'tree'."""
    return {
        w: synthesize_command_waveform(w, sample_rate=sample_rate)
        for w in TEMPLATE_WORDS
    }


def build_synthetic_noise_bank(
    sample_rate: int = SAMPLE_RATE,
    duration_sec: float = 5.0,
) -> dict[str, np.ndarray]:
    """Build deterministic fallback noise recordings for offline SNR mixing."""
    n = int(round(sample_rate * duration_sec))
    rng = np.random.default_rng(2026)

    white = rng.standard_normal(n).astype(np.float32)
    white /= max(float(np.max(np.abs(white))), 1e-6) * 2.0

    # Pink-ish noise via 1/sqrt(f) spectral shaping
    w_raw = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    pink = np.fft.irfft(np.fft.rfft(w_raw) * scale, n=n).astype(np.float32)
    pink /= max(float(np.max(np.abs(pink))), 1e-6) * 2.0

    # Cafe-like hum + modulated chatter band
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    hum = (
        0.3 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.5
        * _bandlimited_noise(rng, n, sample_rate, 300.0, 2600.0).astype(
            np.float32
        )
    )
    hum /= max(float(np.max(np.abs(hum))), 1e-6) * 2.0

    return {
        "synthetic_white": np.ascontiguousarray(white, dtype=np.float32),
        "synthetic_pink": np.ascontiguousarray(pink, dtype=np.float32),
        "synthetic_cafe_hum": np.ascontiguousarray(hum, dtype=np.float32),
    }


def _extract_feature_descriptor(features: np.ndarray) -> np.ndarray:
    """Compute a normalized time-frequency descriptor from (T, D) features."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros(1, dtype=np.float64)

    n_time = 6
    n_bands = min(8, arr.shape[1])
    time_chunks = np.array_split(arr, n_time, axis=0)

    mean_grid = np.zeros((n_time, n_bands), dtype=np.float64)
    std_grid = np.zeros((n_time, n_bands), dtype=np.float64)
    energy_env = np.zeros(n_time, dtype=np.float64)

    for ti, t_chunk in enumerate(time_chunks):
        energy_env[ti] = float(np.mean(np.linalg.norm(t_chunk, axis=1)))
        band_chunks = np.array_split(t_chunk, n_bands, axis=1)
        for bi, b_chunk in enumerate(band_chunks):
            mean_grid[ti, bi] = float(np.mean(b_chunk))
            std_grid[ti, bi] = float(np.std(b_chunk))

    def _zscore(vec: np.ndarray) -> np.ndarray:
        flat = vec.reshape(-1)
        return (flat - float(np.mean(flat))) / (float(np.std(flat)) + 1e-6)

    desc = np.concatenate(
        [
            _zscore(mean_grid),
            0.5 * _zscore(std_grid),
            0.8 * _zscore(energy_env),
        ]
    )
    norm = float(np.linalg.norm(desc))
    if norm > 1e-9:
        desc /= norm
    return desc


class EnergyTemplateKeywordPredictor:
    """Genuine DSP template-matching predictor backed by any AcousticFrontend.

    Computes template descriptors strictly by passing synthetic acoustic
    prototypes through ``frontend.extract(...)`` at initialization, then scores
    incoming waveforms using only features extracted from the input waveform.
    """

    def __init__(
        self,
        frontend: AcousticFrontend | None = None,
        *,
        name: str = "dsp_energy_template",
        temperature: float = 0.04,
        class_names: Sequence[str] = TEMPLATE_WORDS,
    ) -> None:
        resolved_fe = frontend if frontend is not None else MockFrontend()
        self.frontend = resolved_fe
        self.name = f"{name} ({resolved_fe.name})"
        self.frontend_name = resolved_fe.name
        self.temperature = float(temperature)
        self.class_names = tuple(class_names)

        self._templates: dict[str, np.ndarray] = {}
        for word in self.class_names:
            proto = synthesize_command_waveform(
                word, sample_rate=resolved_fe.sample_rate
            )
            proto_feats = self.frontend.extract(proto)
            self._templates[word] = _extract_feature_descriptor(proto_feats)

    def predict(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> CommandPrediction:
        """Classify audio strictly via front-end feature similarity."""
        if isinstance(audio_or_cmd, str):
            return _as_simulated_prediction(
                audio_or_cmd,
                model_name=self.name,
                frontend_name=self.frontend_name,
                class_names=self.class_names,
            )

        t0 = time.perf_counter()
        wav = normalize_waveform(
            audio_or_cmd,
            target_len=_target_len_for_rate(self.frontend.sample_rate),
            sample_rate=sample_rate,
            target_sample_rate=self.frontend.sample_rate,
        )
        feats = self.frontend.extract(wav)
        desc = _extract_feature_descriptor(feats)
        logits = np.array(
            [
                float(np.dot(desc, self._templates[w]))
                / max(self.temperature, 1e-4)
                for w in self.class_names
            ],
            dtype=np.float32,
        )
        raw_label, conf, probs = softmax_probs(logits, self.class_names)
        cmd = raw_label if raw_label in SNAKE_COMMANDS else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CommandPrediction(
            command=cmd,
            raw_label=raw_label,
            confidence=conf,
            probs=probs,
            latency_ms=latency_ms,
            frontend_features=feats,
            model_name=self.name,
            frontend_name=self.frontend_name,
            reason="accepted" if cmd is not None else "non_command",
        )


def _find_repo_and_main_root() -> tuple[Path, Path | None]:
    """Locate current repo/worktree root and parent main repo without git."""
    repo_root = Path(__file__).resolve().parents[3]
    dot_git = repo_root / ".git"
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (repo_root / gitdir).resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    common_rel = commondir_file.read_text(
                        encoding="utf-8"
                    ).strip()
                    common_dir = (gitdir / common_rel).resolve()
                    return repo_root, common_dir.parent
        except OSError:
            pass
    return repo_root, None


def resolve_data_root(explicit: str | Path | None = None) -> Path | None:
    """Resolve GSC v2 data directory across worktree, env, and main repo."""
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get("SPEECH_KWS_DATA_ROOT", "").strip()
    if env_val:
        return Path(env_val)

    repo_root, main_root = _find_repo_and_main_root()
    candidates = [Path.cwd() / "data", repo_root / "data"]
    if main_root is not None:
        candidates.append(main_root / "data")
    for cand in candidates:
        if (cand / "manifests" / "gsc_v2_manifest.csv").is_file():
            return cand
    return None


def resolve_runs_root(explicit: str | Path | None = None) -> Path | None:
    """Resolve runs directory across worktree, env, and main repo."""
    if explicit is not None:
        return Path(explicit)
    env_val = (
        os.environ.get("SPEECH_KWS_RUNS_DIR")
        or os.environ.get("SPEECH_KWS_RUNS_ROOT")
        or ""
    ).strip()
    if env_val:
        return Path(env_val)

    repo_root, main_root = _find_repo_and_main_root()
    candidates = [Path.cwd() / "runs", repo_root / "runs"]
    if main_root is not None:
        candidates.append(main_root / "runs")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata describing a discovered trained model checkpoint."""

    run_name: str
    model_type: str
    frontend_type: str
    checkpoint_path: Path
    config_path: Path | None


def _infer_checkpoint_metadata(
    ckpt_path: Path, cfg_path: Path | None
) -> tuple[str, str]:
    """Infer (model_type, frontend_type) from config.yaml or filename."""
    if cfg_path is not None and cfg_path.is_file():
        try:
            cfg = load_config(cfg_path)
            model_cfg = cfg.get("model", {})
            model_type = str(model_cfg.get("type", "conformer")).lower()
            fe_type = str(
                model_cfg.get(
                    "frontend",
                    "mfcc_39" if model_type == "gmm_hmm" else "log_mel",
                )
            ).lower()
            return model_type, fe_type
        except Exception:
            pass

    lower = str(ckpt_path).lower()
    if ckpt_path.suffix in (".pkl", ".joblib") or "gmm" in lower:
        return "gmm_hmm", "mfcc_39"
    if "sincnet" in lower:
        return "conformer", "sincnet"
    return "conformer", "log_mel"


def discover_checkpoints(
    runs_roots: str | Path | Sequence[str | Path] | None = None,
) -> list[CheckpointInfo]:
    """Discover trained Conformer or GMM-HMM checkpoints under runs roots."""
    roots: list[Path] = []
    if runs_roots is None:
        resolved = resolve_runs_root()
        if resolved is not None:
            roots.append(resolved)
    elif isinstance(runs_roots, (str, Path)):
        roots.append(Path(runs_roots))
    else:
        roots.extend(Path(r) for r in runs_roots)

    seen_paths: set[Path] = set()
    found: list[tuple[int, float, CheckpointInfo]] = []
    patterns = (
        "*/checkpoints/*.pt",
        "*/*.pt",
        "*.pt",
        "*/*.pkl",
        "*/checkpoints/*.pkl",
        "*/*.joblib",
    )

    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for ckpt_path in root.glob(pat):
                resolved_ckpt = ckpt_path.resolve()
                if resolved_ckpt in seen_paths or not resolved_ckpt.is_file():
                    continue
                seen_paths.add(resolved_ckpt)
                run_dir = (
                    ckpt_path.parent.parent
                    if ckpt_path.parent.name == "checkpoints"
                    else ckpt_path.parent
                )
                cfg_candidate = run_dir / "config.yaml"
                cfg_path = cfg_candidate if cfg_candidate.is_file() else None
                model_type, fe_type = _infer_checkpoint_metadata(
                    ckpt_path, cfg_path
                )
                priority = 0 if ckpt_path.name == "best.pt" else 1
                mtime = ckpt_path.stat().st_mtime
                found.append(
                    (
                        priority,
                        -mtime,
                        CheckpointInfo(
                            run_name=run_dir.name,
                            model_type=model_type,
                            frontend_type=fe_type,
                            checkpoint_path=ckpt_path,
                            config_path=cfg_path,
                        ),
                    )
                )

    found.sort(
        key=lambda item: (item[0], item[1], str(item[2].checkpoint_path))
    )
    return [item[2] for item in found]


def load_conformer_from_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
    name: str | None = None,
) -> ConformerKWSPredictor:
    """Load a ConformerKWS checkpoint and wrap it as ConformerKWSPredictor."""
    ckpt_p = Path(checkpoint_path)
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise ValueError(
            f"Unsupported checkpoint payload type: {type(payload)!r}."
        )

    run_dir = (
        ckpt_p.parent.parent
        if ckpt_p.parent.name == "checkpoints"
        else ckpt_p.parent
    )
    cfg: dict[str, Any] = {}
    if config_path is not None and Path(config_path).is_file():
        cfg = load_config(config_path)
    else:
        candidates = (
            [ckpt_p.parent.parent / "config.yaml"]
            if ckpt_p.parent.name == "checkpoints"
            else [
                ckpt_p.parent / "config.yaml",
                ckpt_p.parent.parent / "config.yaml",
            ]
        )
        cfg_file = next((cand for cand in candidates if cand.is_file()), None)
        if cfg_file is not None:
            cfg = load_config(cfg_file)
        elif isinstance(payload, dict) and isinstance(
            payload.get("config"), dict
        ):
            cfg = payload["config"]

    model_cfg = cfg.get("model", {})
    audio_cfg = cfg.get("audio", {})
    conf_cfg = cfg.get("conformer", {})
    sinc_cfg = model_cfg.get("sincnet", {})

    is_sincnet = model_cfg.get("frontend") == "sincnet" or any(
        k.startswith("frontend.alpha") for k in state_dict
    )
    if is_sincnet:
        frontend: nn.Module = SincNetFrontend(
            n_filters=int(sinc_cfg.get("n_filters", 80)),
            kernel_size=int(sinc_cfg.get("kernel_size", 401)),
            sample_rate=int(audio_cfg.get("sample_rate", SAMPLE_RATE)),
            f_min=float(sinc_cfg.get("f_min", 50.0)),
            f_max=float(sinc_cfg.get("f_max", 7950.0)),
            min_bw=float(sinc_cfg.get("min_bw", 50.0)),
            pool_kernel=int(sinc_cfg.get("pool_kernel", 400)),
            hop_length=int(sinc_cfg.get("hop_length", 160)),
            init_mode=str(sinc_cfg.get("init_mode", "mel")),
        )
    else:
        frontend = LogMelFrontend(
            sample_rate=int(audio_cfg.get("sample_rate", SAMPLE_RATE)),
            n_fft=int(audio_cfg.get("n_fft", 512)),
            win_length=int(audio_cfg.get("win_length", 400)),
            hop_length=int(audio_cfg.get("hop_length", 160)),
            n_mels=int(audio_cfg.get("n_mels", 80)),
            f_min=float(audio_cfg.get("f_min", 50.0)),
            f_max=float(audio_cfg.get("f_max", 8000.0)),
        )

    cls_weight = state_dict.get("classifier.weight")
    num_classes = (
        int(cls_weight.shape[0]) if cls_weight is not None else len(CLASSES_35)
    )
    if num_classes == len(CLASSES_35):
        class_names: Sequence[str] = CLASSES_35
    elif num_classes == len(CLASSES_12):
        class_names = CLASSES_12
    elif num_classes == len(SNAKE_COMMANDS):
        class_names = SNAKE_COMMANDS
    else:
        class_names = tuple(f"class_{i}" for i in range(num_classes))

    model = ConformerKWS(
        frontend=frontend,
        num_classes=num_classes,
        input_dim=int(conf_cfg.get("input_dim", 80)),
        num_heads=int(conf_cfg.get("num_heads", 4)),
        ffn_dim=int(conf_cfg.get("ffn_dim", 128)),
        num_layers=int(conf_cfg.get("num_layers", 4)),
        depthwise_conv_kernel_size=int(
            conf_cfg.get("depthwise_conv_kernel_size", 31)
        ),
        dropout=float(conf_cfg.get("dropout", 0.1)),
        use_group_norm=bool(conf_cfg.get("use_group_norm", True)),
        pooling=str(conf_cfg.get("pooling", "mean")),
    )
    model.load_state_dict(state_dict, strict=True)
    run_label = name or f"Conformer ({run_dir.name})"
    return ConformerKWSPredictor(
        model=model,
        class_names=class_names,
        name=run_label,
        device=device,
        checkpoint_loaded=True,
    )


def load_gmm_hmm_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    frontend: AcousticFrontend | None = None,
) -> KWSAdapterPredictor:
    """Load a serialized GMM-HMM KWSModelAdapter artifact if compatible."""
    ckpt_p = Path(checkpoint_path)
    with ckpt_p.open("rb") as fh:
        adapter = pickle.load(fh)
    if not hasattr(adapter, "predict_logits"):
        raise ValueError(
            f"Loaded object from {ckpt_p} does not implement predict_logits."
        )
    protocol = str(getattr(adapter, "protocol", "35class"))
    class_names: Sequence[str] = (
        CLASSES_12 if protocol == "12class" else CLASSES_35
    )
    run_dir = (
        ckpt_p.parent.parent
        if ckpt_p.parent.name == "checkpoints"
        else ckpt_p.parent
    )
    fe = frontend or CallableFrontendAdapter(extract_mfcc_39, "MFCC-39")
    return KWSAdapterPredictor(
        adapter=adapter,
        class_names=class_names,
        frontend=fe,
        name=f"GMM-HMM ({run_dir.name})",
    )


def build_default_frontend_registry() -> dict[str, AcousticFrontend]:
    """Build the default DI registry of acoustic front-ends for Snake."""
    return {
        "Log-Mel (80, Torch)": TorchFrontendAdapter(
            LogMelFrontend(), name="Log-Mel (80, Torch)"
        ),
        "SincNet (Mel-init)": TorchFrontendAdapter(
            SincNetFrontend(init_mode="mel"), name="SincNet (Mel-init)"
        ),
        "SincNet (Linear-init)": TorchFrontendAdapter(
            SincNetFrontend(init_mode="linear"), name="SincNet (Linear-init)"
        ),
        "MFCC-39 (+D+DD)": CallableFrontendAdapter(
            extract_mfcc_39, name="MFCC-39 (+D+DD)"
        ),
        "Log-Mel (80, Librosa)": CallableFrontendAdapter(
            extract_log_mel, name="Log-Mel (80, Librosa)"
        ),
        "LPCC-16": CallableFrontendAdapter(extract_lpcc, name="LPCC-16"),
        "PLP-13": CallableFrontendAdapter(extract_plp, name="PLP-13"),
        "Mock Spectral (NumPy)": MockFrontend(name="Mock Spectral (NumPy)"),
    }


def _make_conformer_factory(
    *, use_sincnet: bool = False
) -> Callable[[AcousticFrontend], ConformerKWSPredictor]:
    def _factory(frontend: AcousticFrontend) -> ConformerKWSPredictor:
        if isinstance(frontend, TorchFrontendAdapter) and isinstance(
            frontend.module, (LogMelFrontend, SincNetFrontend)
        ):
            fe_mod = frontend.module
            tag = frontend.name
        elif use_sincnet:
            fe_mod = SincNetFrontend(init_mode="mel")
            tag = "SincNet (Mel-init)"
        else:
            fe_mod = LogMelFrontend()
            tag = "Log-Mel (80)"
        return ConformerKWSPredictor.from_frontend(
            fe_mod, name=f"ConformerKWS Demo [{tag}]"
        )

    return _factory


def _make_checkpoint_factory(
    info: CheckpointInfo,
) -> Callable[[AcousticFrontend], Any]:
    def _factory(frontend: AcousticFrontend) -> Any:
        if info.model_type == "gmm_hmm":
            return load_gmm_hmm_from_checkpoint(
                info.checkpoint_path, frontend=frontend
            )
        return load_conformer_from_checkpoint(
            info.checkpoint_path, info.config_path
        )

    return _factory


def build_default_model_factories(
    runs_root: str | Path | None = None,
) -> dict[str, Callable[[AcousticFrontend], Any]]:
    """Build default DI factories mapping model names to predictor builders."""
    factories: dict[str, Callable[[AcousticFrontend], Any]] = {
        "DSP Energy-Template (Front-End DI)": (
            lambda fe: EnergyTemplateKeywordPredictor(fe)
        ),
        "Deterministic Simulator": (
            lambda fe: DeterministicCommandPredictor(
                frontend=fe, name="Deterministic Simulator"
            )
        ),
        "ConformerKWS Demo (Untrained Fallback)": _make_conformer_factory(
            use_sincnet=False
        ),
    }
    for info in discover_checkpoints(runs_root):
        label = (
            f"Checkpoint: {info.run_name}/{info.checkpoint_path.name} "
            f"[{info.model_type}:{info.frontend_type}]"
        )
        factories[label] = _make_checkpoint_factory(info)
    return factories
