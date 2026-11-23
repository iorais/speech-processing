"""Manifest construction, speaker-disjoint checks, and eval noise schedules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from speech_kws.data.constants import (
    CLASSES_12,
    CLASSES_35,
    CLIP_SAMPLES,
    CORE_10_WORDS,
    SAMPLE_RATE,
    TEST_INDOMAIN_NOISE_FILES,
    TRAIN_NOISE_FILES,
)

LABEL_TO_IDX_35: dict[str, int] = {w: i for i, w in enumerate(CLASSES_35)}
LABEL_TO_IDX_12: dict[str, int] = {w: i for i, w in enumerate(CLASSES_12)}


def parse_gsc_filename(filename: str) -> tuple[str, int]:
    """Parse '<speaker_id>_nohash_<utt_idx>.wav' into speaker and utt ID."""
    stem = Path(filename).stem
    if "_nohash_" not in stem:
        raise ValueError(
            f"Unexpected GSC filename format (missing '_nohash_'): {filename}"
        )
    speaker_id, utt_str = stem.split("_nohash_", 1)
    return speaker_id, int(utt_str)


def _word_to_label_12(word: str) -> str:
    return word if word in CORE_10_WORDS else "unknown"


def _read_split_list(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Split list not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return {line.strip().replace("\\", "/") for line in fh if line.strip()}


def build_gsc_manifest(gsc_dir: str | Path) -> pd.DataFrame:
    """Scan all 35 GSC v2 folders and build a speaker-disjoint manifest."""
    root = Path(gsc_dir)
    val_set = _read_split_list(root / "validation_list.txt")
    test_set = _read_split_list(root / "testing_list.txt")
    overlap_lists = val_set & test_set
    if overlap_lists:
        raise AssertionError(
            "validation_list.txt and testing_list.txt overlap on "
            f"{len(overlap_lists)} files."
        )

    rows: list[dict[str, Any]] = []
    for word in CLASSES_35:
        word_dir = root / word
        if not word_dir.is_dir():
            raise FileNotFoundError(
                f"Missing word directory in GSC v2: {word_dir}"
            )
        for wav_path in sorted(word_dir.glob("*.wav")):
            rel_path = f"{word}/{wav_path.name}"
            if rel_path in val_set:
                split = "val"
            elif rel_path in test_set:
                split = "test"
            else:
                split = "train"

            speaker_id, utt_idx = parse_gsc_filename(wav_path.name)
            info = sf.info(wav_path)
            if info.samplerate != SAMPLE_RATE:
                raise ValueError(
                    f"Unexpected sample rate {info.samplerate} in {wav_path}"
                )
            if info.channels != 1:
                raise ValueError(
                    f"Expected mono WAV at {wav_path}, got {info.channels}"
                )

            label_12 = _word_to_label_12(word)
            rows.append(
                {
                    "rel_path": rel_path,
                    "split": split,
                    "word": word,
                    "label_35": LABEL_TO_IDX_35[word],
                    "label_12_name": label_12,
                    "label_12": LABEL_TO_IDX_12[label_12],
                    "speaker_id": speaker_id,
                    "utterance_idx": utt_idx,
                    "num_samples": int(info.frames),
                    "sample_rate": int(info.samplerate),
                    "duration_sec": float(info.frames / info.samplerate),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No GSC v2 WAV files discovered in {root}")
    return df


def assert_speaker_disjoint(df: pd.DataFrame) -> dict[str, Any]:
    """Assert zero speaker overlap across train, val, and test splits."""
    split_speakers: dict[str, set[str]] = {}
    split_clips: dict[str, int] = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        split_speakers[split] = set(sub["speaker_id"].unique())
        split_clips[split] = int(len(sub))

    tv_overlap = split_speakers["train"] & split_speakers["val"]
    tt_overlap = split_speakers["train"] & split_speakers["test"]
    vt_overlap = split_speakers["val"] & split_speakers["test"]
    if tv_overlap or tt_overlap or vt_overlap:
        raise AssertionError(
            "Speaker leakage detected across official splits: "
            f"train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, "
            f"val∩test={len(vt_overlap)}"
        )

    return {
        "total_clips": int(len(df)),
        "total_speakers": int(df["speaker_id"].nunique()),
        "split_clips": split_clips,
        "split_speakers": {k: len(v) for k, v in split_speakers.items()},
        "overlaps": {"train_val": 0, "train_test": 0, "val_test": 0},
    }


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_rel_path(path: Path, data_root: Path | None) -> str:
    if data_root is not None:
        try:
            return path.resolve().relative_to(data_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.resolve().as_posix()


def build_noise_manifest(
    gsc_dir: str | Path,
    demand_dir: str | Path | None = None,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Catalog train GSC, held-out in-domain GSC, and unseen DEMAND noise."""
    gsc_root = Path(gsc_dir)
    bg_dir = gsc_root / "_background_noise_"
    root_for_rel = (
        Path(data_root) if data_root is not None else gsc_root.parent.parent
    )

    # Verify strict partition between train and test_indomain GSC noise files
    overlap = set(TRAIN_NOISE_FILES) & set(TEST_INDOMAIN_NOISE_FILES)
    if overlap:
        raise AssertionError(
            f"Overlapping train/test noise files: {sorted(overlap)}"
        )

    entries: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _add_entry(
        noise_id: str, partition: str, domain: str, wav_path: Path
    ) -> None:
        if not wav_path.is_file():
            raise FileNotFoundError(f"Missing noise file: {wav_path}")
        info = sf.info(wav_path)
        if info.samplerate != SAMPLE_RATE:
            raise ValueError(
                f"Noise file {wav_path} has sr={info.samplerate}, "
                f"expected {SAMPLE_RATE}"
            )
        digest = _sha256_file(wav_path)
        if digest in seen_hashes:
            raise AssertionError(
                f"Duplicate audio content detected for noise file {wav_path}"
            )
        seen_hashes.add(digest)
        entries.append(
            {
                "noise_id": noise_id,
                "partition": partition,
                "domain": domain,
                "path": _resolve_rel_path(wav_path, root_for_rel),
                "num_samples": int(info.frames),
                "sample_rate": int(info.samplerate),
                "duration_sec": float(info.frames / info.samplerate),
                "sha256": digest,
            }
        )

    for fname in TRAIN_NOISE_FILES:
        _add_entry(Path(fname).stem, "train", "gsc_train", bg_dir / fname)

    for fname in TEST_INDOMAIN_NOISE_FILES:
        _add_entry(
            Path(fname).stem, "test_indomain", "indomain", bg_dir / fname
        )

    if demand_dir is not None:
        demand_root = Path(demand_dir)
        for pack_name, noise_id in (
            ("STRAFFIC", "demand_straffic"),
            ("PCAFETER", "demand_pcafeter"),
        ):
            wav_path = demand_root / pack_name / "ch01.wav"
            if wav_path.is_file():
                _add_entry(noise_id, "test_ood", "ood", wav_path)

    return {
        "sample_rate": SAMPLE_RATE,
        "entries": entries,
    }


def build_eval_noise_schedule(
    test_df: pd.DataFrame,
    noise_manifest: dict[str, Any],
    seed: int = 20261122,
) -> pd.DataFrame:
    """Pair each test clip with deterministic in-domain and OOD offsets."""
    rng = np.random.default_rng(seed)
    by_partition: dict[str, list[dict[str, Any]]] = {"indomain": [], "ood": []}
    for entry in noise_manifest["entries"]:
        if entry["partition"] == "test_indomain":
            by_partition["indomain"].append(entry)
        elif entry["partition"] == "test_ood":
            by_partition["ood"].append(entry)

    if not by_partition["indomain"]:
        raise ValueError(
            "No test_indomain noise entries found in noise_manifest."
        )

    test_sub = test_df.reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for domain in ("indomain", "ood"):
        pool = by_partition[domain]
        if not pool:
            continue
        for clip_idx, row in test_sub.iterrows():
            entry = pool[int(rng.integers(0, len(pool)))]
            max_start = max(1, int(entry["num_samples"]) - CLIP_SAMPLES)
            start_sample = int(rng.integers(0, max_start))
            rows.append(
                {
                    "clip_idx": int(clip_idx),
                    "rel_path": row["rel_path"],
                    "domain": domain,
                    "noise_id": entry["noise_id"],
                    "start_sample": start_sample,
                }
            )
    return pd.DataFrame(rows)


def build_test_silence_slices(
    noise_manifest: dict[str, Any],
    n_clips: int = 408,
    seed: int = 20261122,
) -> pd.DataFrame:
    """Build held-out test silence slices from test_indomain noise files."""
    indomain = [
        e
        for e in noise_manifest["entries"]
        if e["partition"] == "test_indomain"
    ]
    if not indomain:
        raise ValueError(
            "Cannot build test silence slices without test_indomain noise."
        )

    rng = np.random.default_rng(seed + 1)
    rows: list[dict[str, Any]] = []
    for idx in range(n_clips):
        entry = indomain[idx % len(indomain)]
        max_start = max(1, int(entry["num_samples"]) - CLIP_SAMPLES)
        start_sample = int(rng.integers(0, max_start))
        gain = float(rng.uniform(0.0, 0.1))
        rows.append(
            {
                "slice_idx": idx,
                "noise_id": entry["noise_id"],
                "start_sample": start_sample,
                "gain": gain,
                "label_12_name": "silence",
                "label_12": LABEL_TO_IDX_12["silence"],
            }
        )
    return pd.DataFrame(rows)


def build_speaker_probe_split(
    df: pd.DataFrame,
    split: str = "test",
    min_clips: int = 4,
    train_frac: float = 0.7,
    seed: int = 20261122,
) -> pd.DataFrame:
    """Build within-split utterance partition for Speaker-ID probing."""
    sub = df[df["split"] == split].copy()
    counts = sub.groupby("speaker_id")["rel_path"].count()
    eligible_speakers = sorted(counts[counts >= min_clips].index.tolist())
    if not eligible_speakers:
        raise ValueError(
            f"No speakers in split={split!r} have >= {min_clips} clips "
            "for speaker probing."
        )

    spk_to_idx = {spk: i for i, spk in enumerate(eligible_speakers)}
    rng = np.random.default_rng(seed + 2)

    rows: list[dict[str, Any]] = []
    for spk in eligible_speakers:
        spk_rows = (
            sub[sub["speaker_id"] == spk]
            .sort_values("rel_path")
            .reset_index(drop=True)
        )
        n = len(spk_rows)
        perm = rng.permutation(n)
        n_train = max(1, min(n - 1, int(round(n * train_frac))))
        train_indices = set(perm[:n_train].tolist())
        for i, row in spk_rows.iterrows():
            rows.append(
                {
                    "rel_path": row["rel_path"],
                    "source_split": split,
                    "speaker_id": spk,
                    "speaker_label": spk_to_idx[spk],
                    "word": row["word"],
                    "label_35": int(row["label_35"]),
                    "probe_split": "probe_train"
                    if i in train_indices
                    else "probe_test",
                }
            )
    return pd.DataFrame(rows)


def save_all_manifests(
    gsc_dir: str | Path,
    demand_dir: str | Path | None,
    manifests_dir: str | Path,
    data_root: str | Path | None = None,
    seed: int = 20261122,
) -> dict[str, Any]:
    """Build, validate, and persist all dataset and evaluation manifests."""
    out_dir = Path(manifests_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsc_df = build_gsc_manifest(gsc_dir)
    split_audit = assert_speaker_disjoint(gsc_df)
    gsc_df.to_csv(out_dir / "gsc_v2_manifest.csv", index=False)

    noise_manifest = build_noise_manifest(
        gsc_dir, demand_dir=demand_dir, data_root=data_root
    )
    with (out_dir / "noise_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(noise_manifest, fh, indent=2)

    test_df = gsc_df[gsc_df["split"] == "test"].reset_index(drop=True)
    eval_schedule_df = build_eval_noise_schedule(
        test_df, noise_manifest, seed=seed
    )
    eval_schedule_df.to_csv(out_dir / "eval_noise_schedule.csv", index=False)

    silence_df = build_test_silence_slices(
        noise_manifest, n_clips=408, seed=seed
    )
    silence_df.to_csv(out_dir / "test_silence_slices.csv", index=False)

    probe_df = build_speaker_probe_split(
        gsc_df, split="test", min_clips=4, seed=seed
    )
    probe_df.to_csv(out_dir / "speaker_probe_split.csv", index=False)

    return {
        "split_audit": split_audit,
        "noise_entries": len(noise_manifest["entries"]),
        "eval_noise_rows": int(len(eval_schedule_df)),
        "test_silence_slices": int(len(silence_df)),
        "speaker_probe_clips": int(len(probe_df)),
        "speaker_probe_speakers": int(probe_df["speaker_id"].nunique()),
    }
