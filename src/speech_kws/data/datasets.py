"""PyTorch datasets and 12-class balanced sampler backed by int16 RAM cache."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from speech_kws.data.constants import CLASSES_12, CLASSES_35, CLIP_SAMPLES
from speech_kws.data.noise import (
    extract_noise_slice,
    mix_at_snr,
    random_time_shift,
)
from speech_kws.data.ram_cache import load_wav_int16_fixed

INT16_SCALE = np.float32(1.0 / 32768.0)


class GSCWaveformDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset serving 1.0 s float32 waveforms in [-1, 1] from RAM or disk."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        protocol: str = "35class",
        waveforms_int16: np.ndarray | None = None,
        gsc_dir: str | Path | None = None,
        augment: bool = False,
        max_shift_samples: int = 1600,
        noise_bank: dict[str, np.ndarray] | None = None,
        noise_ids: tuple[str, ...] = (),
        noise_prob: float = 0.8,
        snr_range_db: tuple[float, float] = (0.0, 20.0),
        silence_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        if protocol not in ("35class", "12class"):
            raise ValueError(
                f"Unsupported protocol {protocol!r}; "
                "expected '35class' or '12class'."
            )
        if waveforms_int16 is None and gsc_dir is None:
            raise ValueError(
                "Provide waveforms_int16 cache or gsc_dir for disk loading."
            )
        if waveforms_int16 is not None and len(waveforms_int16) != len(
            manifest_df
        ):
            raise ValueError(
                f"Cache len {len(waveforms_int16)} != "
                f"manifest len {len(manifest_df)}."
            )

        self.df = manifest_df.reset_index(drop=True)
        self.protocol = protocol
        self.waveforms_int16 = waveforms_int16
        self.gsc_dir = Path(gsc_dir) if gsc_dir is not None else None
        self.augment = augment
        self.max_shift_samples = max_shift_samples
        self.noise_bank = noise_bank or {}
        self.noise_ids = tuple(noise_ids)
        self.noise_prob = noise_prob
        self.snr_range_db = snr_range_db
        self.silence_prob = silence_prob
        self.rng = np.random.default_rng(seed)
        self.silence_label = CLASSES_12.index("silence")

        label_col = "label_35" if protocol == "35class" else "label_12"
        self.labels = self.df[label_col].to_numpy(dtype=np.int64)
        self.rel_paths = self.df["rel_path"].tolist()

    @property
    def num_classes(self) -> int:
        """Return target class count for the active protocol."""
        return (
            len(CLASSES_35) if self.protocol == "35class" else len(CLASSES_12)
        )

    def _load_clean(self, idx: int) -> np.ndarray:
        if self.waveforms_int16 is not None:
            raw_i16 = self.waveforms_int16[idx]
        else:
            assert self.gsc_dir is not None
            raw_i16 = load_wav_int16_fixed(
                self.gsc_dir / self.rel_paths[idx], CLIP_SAMPLES
            )
        return raw_i16.astype(np.float32) * INT16_SCALE

    def _sample_noise_slice(self) -> np.ndarray:
        nid = self.noise_ids[int(self.rng.integers(0, len(self.noise_ids)))]
        noise_arr = self.noise_bank[nid]
        max_start = max(1, len(noise_arr) - CLIP_SAMPLES)
        start = int(self.rng.integers(0, max_start))
        return extract_noise_slice(noise_arr, start, CLIP_SAMPLES)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # Optional synthetic silence sample for 12-class training
        if (
            self.augment
            and self.protocol == "12class"
            and self.silence_prob > 0.0
            and self.noise_ids
            and self.rng.random() < self.silence_prob
        ):
            gain = float(self.rng.uniform(0.0, 0.1))
            wav = self._sample_noise_slice() * np.float32(gain)
            return torch.from_numpy(wav), self.silence_label

        wav = self._load_clean(idx)
        label = int(self.labels[idx])

        if self.augment:
            if self.max_shift_samples > 0:
                wav = random_time_shift(
                    wav, max_shift_samples=self.max_shift_samples, rng=self.rng
                )
            if self.noise_ids and self.rng.random() < self.noise_prob:
                noise_slice = self._sample_noise_slice()
                snr_db = float(
                    self.rng.uniform(self.snr_range_db[0], self.snr_range_db[1])
                )
                wav = mix_at_snr(wav, noise_slice, snr_db=snr_db)

        return torch.from_numpy(
            np.ascontiguousarray(wav, dtype=np.float32)
        ), label


class Balanced12ClassSampler(Sampler[int]):
    """Sample ~80% core-10, ~10% unknown, ~10% silence per Warden (2018)."""

    def __init__(
        self,
        labels_12: np.ndarray,
        epoch_size: int | None = None,
        unknown_frac: float = 0.10,
        seed: int = 42,
    ) -> None:
        self.labels = np.asarray(labels_12, dtype=np.int64)
        self.unknown_idx = CLASSES_12.index("unknown")
        self.core_indices = np.where(self.labels < self.unknown_idx)[0]
        self.unknown_indices = np.where(self.labels == self.unknown_idx)[0]
        if len(self.core_indices) == 0 or len(self.unknown_indices) == 0:
            raise ValueError(
                "Balanced12ClassSampler requires core-10 and unknown samples."
            )

        # Target ~8:1 core:unknown within non-silence clips (via silence_prob).
        unknown_frac = float(unknown_frac)
        if not (0.0 <= unknown_frac < 1.0):
            raise ValueError(
                f"unknown_frac must be in [0.0, 1.0), got {unknown_frac}."
            )
        self.unknown_frac = unknown_frac
        self.epoch_size = (
            epoch_size
            if epoch_size is not None
            else len(self.core_indices)
            + int(
                round(
                    len(self.core_indices) * unknown_frac / (1.0 - unknown_frac)
                )
            )
        )
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.epoch_size

    def __iter__(self) -> Iterator[int]:
        n_unknown = int(round(self.epoch_size * self.unknown_frac))
        n_core = self.epoch_size - n_unknown
        chosen_core = self.rng.choice(
            self.core_indices,
            size=n_core,
            replace=n_core > len(self.core_indices),
        )
        chosen_unk = self.rng.choice(
            self.unknown_indices,
            size=n_unknown,
            replace=n_unknown > len(self.unknown_indices),
        )
        combined = np.concatenate([chosen_core, chosen_unk])
        self.rng.shuffle(combined)
        return iter(combined.tolist())
