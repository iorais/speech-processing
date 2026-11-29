"""Model 4: Whisper-tiny zero-shot ASR cascade and frozen-encoder linear head.

Implements both Whisper-tiny evaluation modes for Experiment 4:
1. Zero-shot ASR cascade (strict exact-match and homophone-normalized match).
2. Frozen Whisper-tiny encoder slicing only the active first 50 frames (1.0 s)
   of the 30 s padded encoder output, followed by a lightweight linear head.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from speech_kws.data.constants import CLASSES_35, SAMPLE_RATE

HOMOPHONE_MAP: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "to": "two",
    "too": "two",
    "for": "four",
    "fore": "four",
    "won": "one",
    "ate": "eight",
    "write": "right",
    "rite": "right",
    "know": "no",
}

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")


def normalize_whisper_transcript(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace from ASR output."""
    cleaned = _PUNCT_RE.sub(" ", str(text).lower())
    return " ".join(cleaned.split())


def match_whisper_transcript(
    text: str,
    classes: tuple[str, ...] = CLASSES_35,
    normalize_homophones: bool = False,
) -> int:
    """Map a decoded Whisper transcript to a class index or ``-1`` (OOV).

    Args:
        text: Raw decoded Whisper transcript string.
        classes: Ordered tuple of canonical class names.
        normalize_homophones: If True, map digits and exact English homophones
            (e.g. ``"2"``/``"to"`` -> ``"two"``, ``"for"`` -> ``"four"``) and
            inspect the first token if multiple tokens are decoded.

    Returns:
        Matched integer class index in ``[0, len(classes))``, or ``-1`` if no
        valid class matches.
    """
    class_to_idx = {name: i for i, name in enumerate(classes)}
    norm = normalize_whisper_transcript(text)
    if not norm:
        return -1

    if norm in class_to_idx:
        return class_to_idx[norm]

    if not normalize_homophones:
        return -1

    if norm in HOMOPHONE_MAP and HOMOPHONE_MAP[norm] in class_to_idx:
        return class_to_idx[HOMOPHONE_MAP[norm]]

    tokens = norm.split()
    if tokens:
        first = HOMOPHONE_MAP.get(tokens[0], tokens[0])
        if first in class_to_idx:
            return class_to_idx[first]
    return -1


class WhisperEncoderLinearHead(nn.Module):
    """Lightweight LayerNorm + Linear classifier on mean-pooled encoder frames.

    Expects pre-pooled ``(B, hidden_size)`` embeddings derived from slicing
    only the active first ``active_frames`` (default 50 = 1.0 s) of Whisper's
    30 s padded encoder output.
    """

    def __init__(
        self,
        hidden_size: int = 384,
        num_classes: int = len(CLASSES_35),
        active_frames: int = 50,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or num_classes < 2 or active_frames < 1:
            raise ValueError(
                f"Invalid WhisperEncoderLinearHead dims: hidden={hidden_size}, "
                f"num_classes={num_classes}, active_frames={active_frames}."
            )
        self.hidden_size = int(hidden_size)
        self.num_classes = int(num_classes)
        self.active_frames = int(active_frames)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, self.num_classes)

    def pool_encoder_frames(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Slice active first ``active_frames`` and mean-pool over time."""
        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected 3D encoder states (B, T, D), got "
                f"{tuple(hidden_states.shape)}."
            )
        active = hidden_states[:, : self.active_frames, :]
        return active.mean(dim=1)

    def forward(self, pooled_embeddings: torch.Tensor) -> torch.Tensor:
        """Map pooled ``(B, hidden_size)`` embeddings to class logits."""
        return self.classifier(self.norm(pooled_embeddings))


def extract_whisper_active_embeddings(
    waveforms: np.ndarray,
    processor: Any,
    encoder: nn.Module,
    device: torch.device,
    active_frames: int = 50,
    batch_size: int = 64,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Extract mean-pooled first-``active_frames`` Whisper encoder embeddings.

    Args:
        waveforms: Float32 waveform array of shape ``(N, L)``.
        processor: HuggingFace ``WhisperProcessor`` (or compatible callable).
        encoder: Frozen ``WhisperEncoder`` module.
        device: Target PyTorch device.
        active_frames: Number of leading encoder frames to retain (50 = 1.0 s).
        batch_size: Batch size for encoder forward passes.
        sample_rate: Audio sampling rate (16000 Hz).

    Returns:
        Float32 array of shape ``(N, hidden_size)``.
    """
    wav_arr = np.asarray(waveforms, dtype=np.float32)
    if wav_arr.ndim == 1:
        wav_arr = wav_arr[np.newaxis, :]
    if wav_arr.ndim != 2 or wav_arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D waveforms, got {wav_arr.shape}."
        )

    encoder.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, wav_arr.shape[0], batch_size):
            batch_wavs = [w for w in wav_arr[start : start + batch_size]]
            inputs = processor(
                batch_wavs,
                sampling_rate=sample_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device)
            enc_out = encoder(input_features=input_features)
            hidden = (
                enc_out.last_hidden_state
                if hasattr(enc_out, "last_hidden_state")
                else enc_out[0]
            )
            pooled = hidden[:, :active_frames, :].mean(dim=1)
            chunks.append(pooled.detach().cpu().float().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


class WhisperLinearHeadAdapter:
    """``KWSModelAdapter`` wrapping frozen Whisper encoder + linear head."""

    def __init__(
        self,
        processor: Any,
        encoder: nn.Module,
        head: WhisperEncoderLinearHead,
        device: torch.device,
        protocol: str = "35class",
        name: str = "whisper_tiny_linear",
        batch_size: int = 64,
    ) -> None:
        self.processor = processor
        self.encoder = encoder.to(device).eval()
        self.head = head.to(device).eval()
        self.device = device
        self.protocol = protocol
        self.name = name
        self.batch_size = int(batch_size)

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        """Predict float32 logits for ``(B, 16000)`` waveforms."""
        arr = np.asarray(waveforms, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected 1D or 2D waveforms, got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return np.empty((0, self.head.num_classes), dtype=np.float32)

        embs = extract_whisper_active_embeddings(
            arr,
            processor=self.processor,
            encoder=self.encoder,
            device=self.device,
            active_frames=self.head.active_frames,
            batch_size=self.batch_size,
        )
        with torch.inference_mode():
            emb_t = torch.from_numpy(embs).to(self.device)
            logits = self.head(emb_t)
        return np.ascontiguousarray(
            logits.detach().cpu().float().numpy(), dtype=np.float32
        )


def evaluate_whisper_zero_shot(
    waveforms: np.ndarray,
    targets: np.ndarray,
    processor: Any,
    model: nn.Module,
    device: torch.device,
    language: str = "en",
    batch_size: int = 32,
    classes: tuple[str, ...] = CLASSES_35,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Run batched Whisper zero-shot decoding and score strict & homophone acc.

    Args:
        waveforms: Float32 waveforms ``(N, L)``.
        targets: Integer ground-truth class indices ``(N,)``.
        processor: ``WhisperProcessor`` instance.
        model: ``WhisperForConditionalGeneration`` instance.
        device: Target PyTorch device.
        language: Forced decoding language (default ``"en"``).
        batch_size: Generation batch size.
        classes: Ordered class vocabulary tuple.
        max_new_tokens: Max tokens to generate per 1 s clip.

    Returns:
        Dictionary with strict/homophone accuracies, OOV rates, and raw
        prediction arrays.
    """
    wav_arr = np.asarray(waveforms, dtype=np.float32)
    tgt_arr = np.asarray(targets, dtype=np.int64)
    if wav_arr.shape[0] != tgt_arr.shape[0] or wav_arr.shape[0] == 0:
        raise ValueError(
            f"Mismatched or empty inputs: {wav_arr.shape} vs {tgt_arr.shape}."
        )

    model.eval()
    transcripts: list[str] = []
    with torch.inference_mode():
        for start in range(0, wav_arr.shape[0], batch_size):
            batch_wavs = [w for w in wav_arr[start : start + batch_size]]
            inputs = processor(
                batch_wavs,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device)
            gen_ids = model.generate(
                input_features,
                language=language,
                task="transcribe",
                max_new_tokens=int(max_new_tokens),
            )
            decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
            transcripts.extend(str(t) for t in decoded)

    strict_preds = np.asarray(
        [
            match_whisper_transcript(
                t, classes=classes, normalize_homophones=False
            )
            for t in transcripts
        ],
        dtype=np.int64,
    )
    homo_preds = np.asarray(
        [
            match_whisper_transcript(
                t, classes=classes, normalize_homophones=True
            )
            for t in transcripts
        ],
        dtype=np.int64,
    )

    strict_acc = float(np.mean(strict_preds == tgt_arr))
    homo_acc = float(np.mean(homo_preds == tgt_arr))
    strict_oov = float(np.mean(strict_preds < 0))
    homo_oov = float(np.mean(homo_preds < 0))

    return {
        "n_clips": int(len(tgt_arr)),
        "strict_acc": strict_acc,
        "homophone_acc": homo_acc,
        "strict_oov_rate": strict_oov,
        "homophone_oov_rate": homo_oov,
        "strict_preds": strict_preds,
        "homophone_preds": homo_preds,
        "transcripts": transcripts,
    }
