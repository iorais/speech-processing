"""Left-to-right Bakis GMM-HMM keyword spotting model and adapter."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
from hmmlearn.hmm import GMMHMM

from speech_kws.data.constants import (
    CLASSES_12,
    CLASSES_35,
    CLIP_SAMPLES,
    CORE_10_WORDS,
    SAMPLE_RATE,
)
from speech_kws.features.mfcc import extract_mfcc_39

NON_CORE_WORDS_25: tuple[str, ...] = tuple(
    w for w in CLASSES_35 if w not in CORE_10_WORDS
)

_EVAL_WORD_HMMS: dict[str, _ClampedGMMHMM] | None = None
_EVAL_SILENCE_HMM: _ClampedGMMHMM | None = None
_EVAL_FEAT_CFG: dict[str, Any] | None = None
_EVAL_PROTOCOL: str = "35class"


def _set_single_thread_blas() -> None:
    """Restrict BLAS/OpenMP thread pools to 1 thread inside worker procs."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def build_bakis_topology(n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Build strict left-to-right Bakis initial and transition matrices.

    Args:
        n_states: Number of hidden states (must be >= 1).

    Returns:
        Tuple of ``(startprob, transmat)`` as float64 arrays where
        ``startprob[0] == 1.0`` and ``transmat`` only allows self-loops
        and single-step forward transitions.

    Raises:
        ValueError: If ``n_states < 1``.
    """
    if n_states < 1:
        raise ValueError(f"n_states must be >= 1, got {n_states}.")
    startprob = np.zeros(n_states, dtype=np.float64)
    startprob[0] = 1.0
    transmat = np.zeros((n_states, n_states), dtype=np.float64)
    for i in range(n_states - 1):
        transmat[i, i] = 0.5
        transmat[i, i + 1] = 0.5
    transmat[n_states - 1, n_states - 1] = 1.0
    return startprob, transmat


class _ClampedGMMHMM(GMMHMM):
    """Picklable GMMHMM enforcing min_covar and repairing zero-sum rows."""

    def _do_mstep(self, stats: dict[str, Any]) -> None:
        # hmmlearn 0.3.3 does not clamp diagonal covars during M-step and can
        # produce 0/0 NaNs when a mixture receives zero posterior mass.
        with np.errstate(divide="ignore", invalid="ignore"):
            super()._do_mstep(stats)

        floor = float(self.min_covar)
        covars = np.asarray(self.covars_, dtype=np.float64)
        covars = np.where(np.isfinite(covars), covars, floor)
        self.covars_ = np.maximum(covars, floor)

        means = np.asarray(self.means_, dtype=np.float64)
        if not np.all(np.isfinite(means)):
            self.means_ = np.where(np.isfinite(means), means, 0.0)

        weights = np.asarray(self.weights_, dtype=np.float64)
        for idx in range(weights.shape[0]):
            row = weights[idx]
            if not np.all(np.isfinite(row)) or float(row.sum()) <= 0.0:
                weights[idx] = 1.0 / float(self.n_mix)
            else:
                row = np.maximum(row, 1.0e-12)
                weights[idx] = row / float(row.sum())
        self.weights_ = weights

        # Repair transmat_ while preserving exact Bakis structural zeros.
        transmat = np.asarray(self.transmat_, dtype=np.float64)
        for idx in range(transmat.shape[0]):
            row = transmat[idx]
            nonzero_mask = row > 0.0
            if not np.all(np.isfinite(row)):
                row = np.where(np.isfinite(row) & (row > 0.0), row, 0.0)
            row_sum = float(row.sum())
            if row_sum <= 0.0:
                row = np.zeros_like(row)
                row[idx] = 1.0
            else:
                row = np.where(nonzero_mask, row / row_sum, 0.0)
            transmat[idx] = row
        self.transmat_ = transmat

        startprob = np.asarray(self.startprob_, dtype=np.float64)
        if not np.all(np.isfinite(startprob)) or float(startprob.sum()) <= 0.0:
            repaired = np.zeros_like(startprob)
            repaired[0] = 1.0
            self.startprob_ = repaired


def _extract_single_mfcc(
    waveform: np.ndarray, feat_cfg: dict[str, Any]
) -> np.ndarray:
    n_mfcc = int(feat_cfg["n_mfcc"])
    feats = extract_mfcc_39(
        waveform=waveform,
        sample_rate=int(feat_cfg["sample_rate"]),
        n_fft=int(feat_cfg["n_fft"]),
        win_length=int(feat_cfg["win_length"]),
        hop_length=int(feat_cfg["hop_length"]),
        n_mfcc=n_mfcc,
        n_mels=int(feat_cfg["n_mels"]),
        f_min=float(feat_cfg["f_min"]),
        f_max=float(feat_cfg["f_max"]),
        cmvn=bool(feat_cfg["cmvn"]),
    )
    if not bool(feat_cfg.get("include_deltas", True)):
        return np.ascontiguousarray(feats[:, :n_mfcc], dtype=np.float32)
    return feats


def _extract_mfcc_chunk(
    args: tuple[np.ndarray, dict[str, Any]],
) -> list[np.ndarray]:
    waveforms_chunk, feat_cfg = args
    return [_extract_single_mfcc(wav, feat_cfg) for wav in waveforms_chunk]


def _fit_single_hmm_job(
    args: tuple[str, list[np.ndarray], dict[str, Any]],
) -> tuple[str, _ClampedGMMHMM]:
    label_name, seqs, hmm_cfg = args
    n_states = int(hmm_cfg["n_states"])
    n_mix = int(hmm_cfg["n_mix"])
    startprob, transmat = build_bakis_topology(n_states)

    hmm = _ClampedGMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type=str(hmm_cfg["covariance_type"]),
        min_covar=float(hmm_cfg["min_covar"]),
        n_iter=int(hmm_cfg["n_iter"]),
        params="stmcw",
        init_params="mcw",
        random_state=int(hmm_cfg["seed"]),
    )
    hmm.startprob_ = startprob
    hmm.transmat_ = transmat

    stacked = np.vstack(seqs).astype(np.float64, copy=False)
    lengths = [int(len(seq)) for seq in seqs]
    # Ensure sufficient frames if tiny synthetic test passes fewer frames
    # than n_mix; otherwise k-means init in hmmlearn raises ValueError.
    if len(stacked) < n_mix:
        reps = (n_mix + len(stacked) - 1) // len(stacked)
        stacked = np.tile(stacked, (reps, 1))
        lengths = [len(stacked)]
    hmm.fit(stacked, lengths=lengths)
    return label_name, hmm


def _init_eval_worker(
    word_hmms: dict[str, _ClampedGMMHMM],
    silence_hmm: _ClampedGMMHMM | None,
    feat_cfg: dict[str, Any],
    protocol: str,
) -> None:
    global _EVAL_WORD_HMMS, _EVAL_SILENCE_HMM, _EVAL_FEAT_CFG, _EVAL_PROTOCOL
    _set_single_thread_blas()
    _EVAL_WORD_HMMS = word_hmms
    _EVAL_SILENCE_HMM = silence_hmm
    _EVAL_FEAT_CFG = feat_cfg
    _EVAL_PROTOCOL = protocol


def _safe_hmm_score(hmm: _ClampedGMMHMM, feat: np.ndarray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        val = float(hmm.score(feat))
    if not np.isfinite(val):
        return -1.0e4
    return val


def _score_features_batch(
    feats: list[np.ndarray],
    word_hmms: dict[str, _ClampedGMMHMM],
    silence_hmm: _ClampedGMMHMM | None,
    protocol: str,
) -> np.ndarray:
    n_samples = len(feats)
    if protocol == "35class":
        n_classes = len(CLASSES_35)
        scores = np.empty((n_samples, n_classes), dtype=np.float32)
        ordered_hmms = [word_hmms[w] for w in CLASSES_35]
        for i, feat in enumerate(feats):
            f64 = np.asarray(feat, dtype=np.float64)
            for j, hmm in enumerate(ordered_hmms):
                scores[i, j] = np.float32(_safe_hmm_score(hmm, f64))
        return scores

    if silence_hmm is None:
        raise RuntimeError(
            "12class scoring requires a fitted silence HMM; none was fitted."
        )
    n_classes = len(CLASSES_12)
    scores = np.empty((n_samples, n_classes), dtype=np.float32)
    core_hmms = [word_hmms[w] for w in CORE_10_WORDS]
    non_core_hmms = [word_hmms[w] for w in NON_CORE_WORDS_25]
    for i, feat in enumerate(feats):
        f64 = np.asarray(feat, dtype=np.float64)
        for j, hmm in enumerate(core_hmms):
            scores[i, j] = np.float32(_safe_hmm_score(hmm, f64))
        unk_score = max(_safe_hmm_score(hmm, f64) for hmm in non_core_hmms)
        scores[i, 10] = np.float32(unk_score)
        scores[i, 11] = np.float32(_safe_hmm_score(silence_hmm, f64))
    return scores


def _score_waveform_chunk(waveforms_chunk: np.ndarray) -> np.ndarray:
    if _EVAL_WORD_HMMS is None or _EVAL_FEAT_CFG is None:
        raise RuntimeError("Eval worker globals were not initialized.")
    feats = [
        _extract_single_mfcc(wav, _EVAL_FEAT_CFG) for wav in waveforms_chunk
    ]
    return _score_features_batch(
        feats=feats,
        word_hmms=_EVAL_WORD_HMMS,
        silence_hmm=_EVAL_SILENCE_HMM,
        protocol=_EVAL_PROTOCOL,
    )


def _normalize_waveforms_2d(waveforms: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveforms, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("Received empty 1D waveform.")
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(
            f"Expected 1D or 2D waveforms array, got shape {arr.shape}."
        )
    if arr.shape[0] > 0 and arr.shape[1] == 0:
        raise ValueError("Waveform time dimension must be > 0.")
    return np.ascontiguousarray(arr, dtype=np.float32)


class GMMHMMCWS:
    """Whole-word Bakis GMM-HMM keyword spotter implementing KWSModelAdapter.

    Trains 35 independent word HMMs (one per ``CLASSES_35`` label) and an
    optional silence HMM so one fitted artifact supports both ``35class`` and
    ``12class`` evaluation protocols.
    """

    def __init__(
        self,
        protocol: str = "35class",
        word_states: int = 6,
        silence_states: int = 3,
        n_mix: int = 6,
        covariance_type: str = "diag",
        min_covar: float = 1.0e-3,
        n_iter: int = 25,
        num_workers: int = 16,
        seed: int = 42,
        parallel_min_batch: int = 32,
        feature_cfg: dict[str, Any] | None = None,
        name: str = "gmm_hmm",
    ) -> None:
        if protocol not in ("35class", "12class"):
            raise ValueError(
                f"Unsupported protocol {protocol!r}; "
                "expected '35class' or '12class'."
            )
        self.name = name
        self.protocol = protocol
        self.word_states = int(word_states)
        self.silence_states = int(silence_states)
        self.n_mix = int(n_mix)
        self.covariance_type = str(covariance_type)
        self.min_covar = float(min_covar)
        self.n_iter = int(n_iter)
        self.num_workers = max(1, int(num_workers))
        self.seed = int(seed)
        self.parallel_min_batch = max(1, int(parallel_min_batch))

        default_feat: dict[str, Any] = {
            "sample_rate": SAMPLE_RATE,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "n_mfcc": 13,
            "n_mels": 40,
            "f_min": 50.0,
            "f_max": 8000.0,
            "cmvn": True,
            "include_deltas": True,
        }
        if feature_cfg is not None:
            default_feat.update(feature_cfg)
        self.feature_cfg = default_feat

        self.word_hmms_: dict[str, _ClampedGMMHMM] = {}
        self.silence_hmm_: _ClampedGMMHMM | None = None
        self.train_stats_: dict[str, float] = {}
        self._eval_pool: ProcessPoolExecutor | None = None

    @classmethod
    def from_config(
        cls, cfg: dict[str, Any], protocol: str | None = None
    ) -> GMMHMMCWS:
        """Instantiate an unfitted ``GMMHMMCWS`` from resolved YAML config.

        Args:
            cfg: Resolved configuration dictionary from ``load_config``.
            protocol: Optional override for ``cfg['training']['protocol']``.

        Returns:
            Configured ``GMMHMMCWS`` instance.
        """
        audio_cfg = cfg.get("audio", {})
        model_cfg = cfg.get("model", {})
        feat_section = model_cfg.get("features", {})
        hmm_cfg = model_cfg.get("hmm", {})
        exp_cfg = cfg.get("experiment", {})
        train_cfg = cfg.get("training", {})

        # Use model.features.n_mels (40 for MFCC-39) rather than audio.n_mels.
        feature_cfg = {
            "sample_rate": int(audio_cfg.get("sample_rate", SAMPLE_RATE)),
            "n_fft": int(audio_cfg.get("n_fft", 512)),
            "win_length": int(audio_cfg.get("win_length", 400)),
            "hop_length": int(audio_cfg.get("hop_length", 160)),
            "n_mfcc": int(feat_section.get("n_mfcc", 13)),
            "n_mels": int(feat_section.get("n_mels", 40)),
            "f_min": float(audio_cfg.get("f_min", 50.0)),
            "f_max": float(audio_cfg.get("f_max", 8000.0)),
            "cmvn": bool(feat_section.get("cmvn", True)),
            "include_deltas": bool(feat_section.get("include_deltas", True)),
        }
        resolved_protocol = str(
            protocol
            if protocol is not None
            else train_cfg.get("protocol", "35class")
        )
        return cls(
            protocol=resolved_protocol,
            word_states=int(hmm_cfg.get("word_states", 6)),
            silence_states=int(hmm_cfg.get("silence_states", 3)),
            n_mix=int(hmm_cfg.get("n_mix", 6)),
            covariance_type=str(hmm_cfg.get("covariance_type", "diag")),
            min_covar=float(hmm_cfg.get("min_covar", 1.0e-3)),
            n_iter=int(hmm_cfg.get("n_iter", 25)),
            num_workers=int(hmm_cfg.get("num_workers", 16)),
            seed=int(exp_cfg.get("seed", 42)),
            feature_cfg=feature_cfg,
            name=str(exp_cfg.get("name", "gmm_hmm")),
        )

    @property
    def class_names(self) -> tuple[str, ...]:
        """Return ordered class labels for the active protocol."""
        return CLASSES_35 if self.protocol == "35class" else CLASSES_12

    @property
    def num_classes(self) -> int:
        """Return number of output classes for the active protocol."""
        return len(self.class_names)

    def _check_fitted(self) -> None:
        if len(self.word_hmms_) != len(CLASSES_35):
            raise RuntimeError(
                "GMMHMMCWS must be fitted with all 35 classes before scoring."
            )
        if self.protocol == "12class" and self.silence_hmm_ is None:
            raise RuntimeError(
                "12class protocol requires a fitted silence HMM."
            )

    def set_protocol(self, protocol: str) -> None:
        """Switch scoring protocol between ``35class`` and ``12class``.

        Args:
            protocol: Target evaluation protocol.

        Raises:
            ValueError: If protocol is invalid.
            RuntimeError: If switching to ``12class`` without a silence HMM.
        """
        if protocol not in ("35class", "12class"):
            raise ValueError(
                f"Unsupported protocol {protocol!r}; "
                "expected '35class' or '12class'."
            )
        if (
            protocol == "12class"
            and self.word_hmms_
            and self.silence_hmm_ is None
        ):
            raise RuntimeError(
                "Cannot switch to '12class' without a fitted silence HMM."
            )
        if protocol != self.protocol:
            self.close()
            self.protocol = protocol

    def extract_features(self, waveforms: np.ndarray) -> list[np.ndarray]:
        """Extract MFCC features for a batch of waveforms.

        Args:
            waveforms: Array of shape ``(B, L)`` or ``(L,)`` float32 audio.

        Returns:
            List of ``B`` feature arrays of shape ``(T, D)`` float32.
        """
        arr = _normalize_waveforms_2d(waveforms)
        if arr.shape[0] == 0:
            return []

        if self.num_workers <= 1 or len(arr) < self.parallel_min_batch:
            return [_extract_single_mfcc(wav, self.feature_cfg) for wav in arr]

        n_workers = min(self.num_workers, len(arr))
        chunks = [
            np.ascontiguousarray(c)
            for c in np.array_split(arr, n_workers)
            if len(c) > 0
        ]
        try:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=len(chunks),
                mp_context=ctx,
                initializer=_set_single_thread_blas,
            ) as pool:
                results = list(
                    pool.map(
                        _extract_mfcc_chunk,
                        [(chunk, self.feature_cfg) for chunk in chunks],
                    )
                )
            feats: list[np.ndarray] = []
            for part in results:
                feats.extend(part)
            return feats
        except (PermissionError, OSError, BrokenProcessPool, RuntimeError):
            return [_extract_single_mfcc(wav, self.feature_cfg) for wav in arr]

    def fit(
        self,
        word_waveforms: dict[str, np.ndarray],
        silence_waveforms: np.ndarray | None = None,
    ) -> GMMHMMCWS:
        """Fit 35 word Bakis GMM-HMMs and an optional silence HMM.

        Args:
            word_waveforms: Mapping from every word in ``CLASSES_35`` to an
                array of shape ``(N_w, CLIP_SAMPLES)`` float32 waveforms.
            silence_waveforms: Optional array of shape ``(N_sil, CLIP_SAMPLES)``
                for the 12-class ``silence`` model.

        Returns:
            Fitted ``self``.

        Raises:
            ValueError: If any of the 35 words is missing or empty.
        """
        missing = [w for w in CLASSES_35 if w not in word_waveforms]
        if missing:
            raise ValueError(
                f"Missing required word classes in word_waveforms: {missing}"
            )
        for word in CLASSES_35:
            if len(word_waveforms[word]) == 0:
                raise ValueError(f"Word class {word!r} has 0 training clips.")
        if self.protocol == "12class" and (
            silence_waveforms is None or len(silence_waveforms) == 0
        ):
            raise ValueError(
                "12class protocol requires non-empty silence_waveforms."
            )

        self.close()
        self.word_hmms_.clear()
        self.silence_hmm_ = None

        t_mfcc0 = time.perf_counter()
        all_wavs: list[np.ndarray] = []
        slices: list[tuple[str, int, int]] = []
        cursor = 0
        for word in CLASSES_35:
            wavs = _normalize_waveforms_2d(word_waveforms[word])
            all_wavs.append(wavs)
            slices.append((word, cursor, cursor + len(wavs)))
            cursor += len(wavs)

        if silence_waveforms is not None and len(silence_waveforms) > 0:
            sil_wavs = _normalize_waveforms_2d(silence_waveforms)
            all_wavs.append(sil_wavs)
            slices.append(("__silence__", cursor, cursor + len(sil_wavs)))
            cursor += len(sil_wavs)

        concat_wavs = np.vstack(all_wavs)
        all_feats = self.extract_features(concat_wavs)
        mfcc_sec = time.perf_counter() - t_mfcc0

        t_fit0 = time.perf_counter()
        jobs: list[tuple[str, list[np.ndarray], dict[str, Any]]] = []
        for idx, (name, start, end) in enumerate(slices):
            is_sil = name == "__silence__"
            n_states = self.silence_states if is_sil else self.word_states
            hmm_cfg = {
                "n_states": n_states,
                "n_mix": self.n_mix,
                "covariance_type": self.covariance_type,
                "min_covar": self.min_covar,
                "n_iter": self.n_iter,
                "seed": self.seed + idx,
            }
            jobs.append((name, all_feats[start:end], hmm_cfg))

        fitted: list[tuple[str, _ClampedGMMHMM]]
        if self.num_workers <= 1 or len(jobs) <= 1:
            fitted = [_fit_single_hmm_job(job) for job in jobs]
        else:
            n_workers = min(self.num_workers, len(jobs))
            try:
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=ctx,
                    initializer=_set_single_thread_blas,
                ) as pool:
                    fitted = list(pool.map(_fit_single_hmm_job, jobs))
            except (PermissionError, OSError, BrokenProcessPool, RuntimeError):
                fitted = [_fit_single_hmm_job(job) for job in jobs]

        for label_name, hmm in fitted:
            if label_name == "__silence__":
                self.silence_hmm_ = hmm
            else:
                self.word_hmms_[label_name] = hmm

        fit_sec = time.perf_counter() - t_fit0
        self.train_stats_ = {
            "mfcc_sec": float(mfcc_sec),
            "fit_sec": float(fit_sec),
            "total_train_sec": float(mfcc_sec + fit_sec),
            "n_clips": float(cursor),
        }
        return self

    def fit_from_arrays(
        self,
        waveforms: np.ndarray,
        words: Sequence[str],
        silence_waveforms: np.ndarray | None = None,
    ) -> GMMHMMCWS:
        """Group flat waveform/word arrays by label and call ``fit``.

        Args:
            waveforms: Array of shape ``(N, CLIP_SAMPLES)`` float32 audio.
            words: Sequence of ``N`` word strings in ``CLASSES_35``.
            silence_waveforms: Optional silence clips for 12-class scoring.

        Returns:
            Fitted ``self``.
        """
        arr = _normalize_waveforms_2d(waveforms)
        if len(arr) != len(words):
            raise ValueError(
                f"Length mismatch: waveforms {len(arr)} vs words {len(words)}."
            )
        grouped_idx: dict[str, list[int]] = {w: [] for w in CLASSES_35}
        for idx, word in enumerate(words):
            if word in grouped_idx:
                grouped_idx[word].append(idx)
        word_waveforms = {
            w: arr[idxs] if idxs else np.empty((0, CLIP_SAMPLES), np.float32)
            for w, idxs in grouped_idx.items()
        }
        return self.fit(word_waveforms, silence_waveforms=silence_waveforms)

    def _get_or_create_eval_pool(self) -> ProcessPoolExecutor | None:
        if self._eval_pool is not None:
            return self._eval_pool
        if self.num_workers <= 1:
            return None
        try:
            ctx = mp.get_context("spawn")
            self._eval_pool = ProcessPoolExecutor(
                max_workers=self.num_workers,
                mp_context=ctx,
                initializer=_init_eval_worker,
                initargs=(
                    self.word_hmms_,
                    self.silence_hmm_,
                    self.feature_cfg,
                    self.protocol,
                ),
            )
            return self._eval_pool
        except (PermissionError, OSError, BrokenProcessPool, RuntimeError):
            self._eval_pool = None
            return None

    def predict_raw_scores(self, waveforms: np.ndarray) -> np.ndarray:
        """Compute unshifted log-likelihood scores of shape ``(B, C)``.

        Args:
            waveforms: Array of shape ``(B, 16000)`` or ``(16000,)`` float32.

        Returns:
            Float32 array of raw HMM log-likelihoods with shape ``(B, C)``.
        """
        self._check_fitted()
        arr = _normalize_waveforms_2d(waveforms)
        if len(arr) == 0:
            return np.empty((0, self.num_classes), dtype=np.float32)

        if self.num_workers > 1 and len(arr) >= self.parallel_min_batch:
            pool = self._get_or_create_eval_pool()
            if pool is not None:
                n_chunks = min(self.num_workers, len(arr))
                chunks = [
                    np.ascontiguousarray(c)
                    for c in np.array_split(arr, n_chunks)
                    if len(c) > 0
                ]
                try:
                    parts = list(pool.map(_score_waveform_chunk, chunks))
                    return np.ascontiguousarray(
                        np.vstack(parts), dtype=np.float32
                    )
                except (
                    PermissionError,
                    OSError,
                    BrokenProcessPool,
                    RuntimeError,
                ):
                    self.close()

        feats = [_extract_single_mfcc(wav, self.feature_cfg) for wav in arr]
        return _score_features_batch(
            feats=feats,
            word_hmms=self.word_hmms_,
            silence_hmm=self.silence_hmm_,
            protocol=self.protocol,
        )

    def predict_logits(self, waveforms: np.ndarray) -> np.ndarray:
        """Predict row-max-shifted log-likelihoods safe for float16 saving.

        Subtracting the row-wise maximum preserves ``argmax`` while ensuring
        every winning class is ``0.0`` and competitor scores stay inside IEEE
        ``float16`` finite range when ``eval/runner.py`` saves ``.npz`` files.

        Args:
            waveforms: Input float32 audio of shape ``(B, 16000)``.

        Returns:
            Float32 array of shifted log-likelihoods of shape ``(B, C)``.
        """
        scores = self.predict_raw_scores(waveforms)
        if len(scores) == 0:
            return scores
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        # Keep extreme log-likelihood differences inside finite float16 range.
        shifted = np.maximum(shifted, np.float32(-65000.0))
        return np.ascontiguousarray(shifted, dtype=np.float32)

    def close(self) -> None:
        """Shut down persistent evaluation worker pool if active."""
        if self._eval_pool is not None:
            self._eval_pool.shutdown(wait=True)
            self._eval_pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_eval_pool"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._eval_pool = None

    def save(self, path: str | Path) -> Path:
        """Serialize fitted GMM-HMM model and metadata via pickle."""
        self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        protocol: str | None = None,
        num_workers: int | None = None,
    ) -> GMMHMMCWS:
        """Load a pickled ``GMMHMMCWS`` model with optional overrides.

        Args:
            path: Path to ``gmm_hmm.pkl``.
            protocol: Optional protocol override (``35class`` or ``12class``).
            num_workers: Optional worker count override.

        Returns:
            Loaded ``GMMHMMCWS`` instance.
        """
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected GMMHMMCWS payload in {path}, got {type(obj)}."
            )
        obj._eval_pool = None
        if num_workers is not None:
            obj.num_workers = max(1, int(num_workers))
        if protocol is not None:
            obj.set_protocol(protocol)
        return obj
