"""Unit tests for Exp 4 Whisper-tiny zero-shot & frozen-encoder linear head."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from speech_kws.data.constants import CLASSES_35, CLIP_SAMPLES
from speech_kws.models.whisper_kws import (
    WhisperEncoderLinearHead,
    WhisperLinearHeadAdapter,
    evaluate_whisper_zero_shot,
    extract_whisper_active_embeddings,
    match_whisper_transcript,
    normalize_whisper_transcript,
)


class _DummyProcessor:
    """Offline mock WhisperProcessor producing (B, 80, 3000) input_features."""

    def __call__(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
        return_tensors: str = "pt",
    ) -> SimpleNamespace:
        del sampling_rate, return_tensors
        batch = len(waveforms)
        feats = torch.zeros((batch, 80, 3000), dtype=torch.float32)
        for idx, wav in enumerate(waveforms):
            feats[idx, 0, :50] = float(np.mean(wav))
        return SimpleNamespace(input_features=feats)

    def batch_decode(
        self, token_ids: torch.Tensor, skip_special_tokens: bool = True
    ) -> list[str]:
        del skip_special_tokens
        vocab = ["Three.", "2!", "for", "tree", "unrecognized phrase"]
        return [vocab[int(row[0].item()) % len(vocab)] for row in token_ids]


class _DummyEncoder(nn.Module):
    """Offline mock WhisperEncoder emitting (B, 1500, 384) states."""

    def forward(self, input_features: torch.Tensor) -> SimpleNamespace:
        batch = input_features.shape[0]
        states = torch.zeros((batch, 1500, 384), dtype=torch.float32)
        # Put signal only in active first 50 frames; pad frames 50..1499 with 99
        states[:, :50, 0] = input_features[:, 0, :50]
        states[:, 50:, :] = 99.0
        return SimpleNamespace(last_hidden_state=states)


class _DummyWhisperGen(nn.Module):
    """Offline mock Whisper generator emitting sequential dummy token IDs."""

    def __init__(self) -> None:
        super().__init__()
        self._offset = 0

    def generate(
        self,
        input_features: torch.Tensor,
        language: str = "en",
        task: str = "transcribe",
        max_new_tokens: int = 16,
    ) -> torch.Tensor:
        del language, task, max_new_tokens
        batch = input_features.shape[0]
        ids = torch.arange(
            self._offset, self._offset + batch, dtype=torch.long
        ).unsqueeze(1)
        self._offset += batch
        return ids


def test_transcript_normalization_and_homophone_matching() -> None:
    """Strict match rejects homophones/digits while homophone mode maps them."""
    assert normalize_whisper_transcript("  Three!! ") == "three"
    assert match_whisper_transcript("Three.", normalize_homophones=False) == (
        CLASSES_35.index("three")
    )
    assert match_whisper_transcript("2", normalize_homophones=False) == -1
    assert match_whisper_transcript("2", normalize_homophones=True) == (
        CLASSES_35.index("two")
    )
    assert match_whisper_transcript("for!", normalize_homophones=True) == (
        CLASSES_35.index("four")
    )
    assert match_whisper_transcript("write", normalize_homophones=True) == (
        CLASSES_35.index("right")
    )
    assert match_whisper_transcript("know", normalize_homophones=True) == (
        CLASSES_35.index("no")
    )
    assert (
        match_whisper_transcript("unknown gibberish", normalize_homophones=True)
        == -1
    )


def test_active_50_frame_slicing_ignores_silence_padding() -> None:
    """Active 50-frame slicing avoids the 96.7% 30s padding frames."""
    proc = _DummyProcessor()
    enc = _DummyEncoder()
    wavs = np.ones((3, CLIP_SAMPLES), dtype=np.float32) * 0.25
    embs = extract_whisper_active_embeddings(
        wavs, proc, enc, device=torch.device("cpu"), active_frames=50
    )
    assert embs.shape == (3, 384)
    # Padded frames hold 99.0; mean over active 50 frames must remain ~0.25.
    assert np.allclose(embs[:, 0], 0.25, atol=1e-5)
    assert np.allclose(embs[:, 1:], 0.0, atol=1e-5)

    head = WhisperEncoderLinearHead(
        hidden_size=384, num_classes=len(CLASSES_35), active_frames=50
    )
    adapter = WhisperLinearHeadAdapter(
        processor=proc, encoder=enc, head=head, device=torch.device("cpu")
    )
    logits = adapter.predict_logits(wavs)
    assert logits.shape == (3, len(CLASSES_35))
    assert np.all(np.isfinite(logits))
    assert adapter.predict_logits(
        np.empty((0, CLIP_SAMPLES), dtype=np.float32)
    ).shape == (0, len(CLASSES_35))


def test_evaluate_whisper_zero_shot_strict_vs_homophone() -> None:
    """Zero-shot evaluator scores strict vs homophone accuracy and OOV rates."""
    proc = _DummyProcessor()
    gen = _DummyWhisperGen()
    wavs = np.zeros((5, CLIP_SAMPLES), dtype=np.float32)
    targets = np.asarray(
        [
            CLASSES_35.index("three"),
            CLASSES_35.index("two"),
            CLASSES_35.index("four"),
            CLASSES_35.index("tree"),
            CLASSES_35.index("yes"),
        ],
        dtype=np.int64,
    )
    res = evaluate_whisper_zero_shot(
        wavs, targets, proc, gen, device=torch.device("cpu"), batch_size=2
    )
    # Strict matches: "Three." (0) and "tree" (3) -> 2/5 = 0.4
    assert np.isclose(res["strict_acc"], 0.4)
    # Homophone matches: "Three.", "2!"->two, "for"->four, "tree" -> 4/5 = 0.8
    assert np.isclose(res["homophone_acc"], 0.8)
    assert np.isclose(res["strict_oov_rate"], 0.6)
    assert np.isclose(res["homophone_oov_rate"], 0.2)
