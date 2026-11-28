"""Run Experiment 3 layer-wise probing on trained Conformer KWS checkpoints.

Evaluates each tapped representation (``frontend``, ``layer_i_mhsa``,
``layer_i_conv``) against:
1. Continuous classical DSP features (MFCC, PLP, LPCC) via regularized
   CCA / PWCCA and out-of-sample Ridge R^2.
2. Discrete Word-ID and Speaker-ID linear probes paired with cross-factor
   control tasks for selectivity (Hewitt & Liang, 2019).
3. Optional untrained random-init Conformer control with identical config.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table

from speech_kws.data.manifests import assert_speaker_disjoint
from speech_kws.data.ram_cache import build_or_load_split_cache
from speech_kws.eval.probing import (
    build_within_split_speaker_partition,
    extract_classical_targets,
    extract_conformer_taps,
    linear_probe_with_control,
    regularized_cca_pwcca,
    ridge_r2_score,
)
from speech_kws.models.conformer import ConformerKWS
from speech_kws.utils.repro import get_device, seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_train_conformer() -> ModuleType:
    """Load ``scripts/train_conformer.py`` to reuse config model builder."""
    script_path = REPO_ROOT / "scripts" / "train_conformer.py"
    spec = importlib.util.spec_from_file_location(
        "_probing_train_conformer", script_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Experiment 3 representation probing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained Conformer checkpoint (e.g. best.pt).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "test"),
        help="Speaker-disjoint split to probe (default: val).",
    )
    parser.add_argument(
        "--max-cca-clips",
        type=int,
        default=500,
        help="Max stratified clips for CCA/PWCCA + Ridge R^2 (default: 500).",
    )
    parser.add_argument(
        "--min-clips-per-speaker",
        type=int,
        default=8,
        help="Minimum clips per speaker for within-split discrete probes.",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=40,
        help="Maximum speakers retained for Speaker-ID & Word-ID probes.",
    )
    parser.add_argument(
        "--cca-reg",
        type=float,
        default=1e-4,
        help="Relative ridge regularization for CCA/PWCCA.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=10.0,
        help="L2 penalty alpha for out-of-sample Ridge R^2.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for activation extraction.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for sampling and control-task mappings.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device string ('auto', 'cpu', 'mps', 'cuda').",
    )
    parser.add_argument(
        "--include-random-baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also probe an untrained random-init Conformer as a control.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to <run_dir>/probing_<split>).",
    )
    return parser.parse_args(argv)


def _stratified_clip_indices(
    split_df: pd.DataFrame, max_clips: int, seed: int
) -> np.ndarray:
    """Deterministically sample up to ``max_clips`` balanced across words."""
    n_total = len(split_df)
    if max_clips <= 0 or max_clips >= n_total:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    words = sorted(split_df["word"].unique().tolist())
    per_word = max(1, max_clips // max(1, len(words)))
    chosen: list[int] = []
    leftover: list[int] = []
    for word in words:
        rows = np.flatnonzero(split_df["word"].to_numpy() == word)
        perm = rng.permutation(rows)
        take = min(len(perm), per_word)
        chosen.extend(int(i) for i in perm[:take])
        leftover.extend(int(i) for i in perm[take:])

    if len(chosen) < max_clips and leftover:
        extra = rng.permutation(np.asarray(leftover, dtype=np.int64))
        chosen.extend(int(i) for i in extra[: max_clips - len(chosen)])
    chosen = chosen[:max_clips]
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


def _probe_single_model(
    model: ConformerKWS,
    cca_wavs: np.ndarray,
    cca_train_mask: np.ndarray,
    cca_test_mask: np.ndarray,
    classical_targets: dict[str, np.ndarray],
    disc_wavs: np.ndarray,
    disc_train_len: int,
    y_word_tr: np.ndarray,
    y_word_te: np.ndarray,
    ctrl_word_tr: np.ndarray,
    ctrl_word_te: np.ndarray,
    y_spk_tr: np.ndarray,
    y_spk_te: np.ndarray,
    ctrl_spk_tr: np.ndarray,
    ctrl_spk_te: np.ndarray,
    device: torch.device,
    batch_size: int,
    cca_reg: float,
    ridge_alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Run all continuous and discrete probes across every layer tap."""
    cca_taps = extract_conformer_taps(
        model, cca_wavs, device=device, batch_size=batch_size
    )
    disc_taps = extract_conformer_taps(
        model, disc_wavs, device=device, batch_size=batch_size
    )

    layer_results: dict[str, Any] = {}
    for tap_key, act in cca_taps.items():
        # Flatten (N_sub, T, D) -> (N_sub * T, D) for frame-level CCA & Ridge.
        x_tr = act[cca_train_mask].reshape(-1, act.shape[-1])
        x_te = act[cca_test_mask].reshape(-1, act.shape[-1])

        continuous_res: dict[str, Any] = {}
        for feat_name, feat_arr in classical_targets.items():
            y_tr = feat_arr[cca_train_mask].reshape(-1, feat_arr.shape[-1])
            y_te = feat_arr[cca_test_mask].reshape(-1, feat_arr.shape[-1])
            cca_out = regularized_cca_pwcca(x_te, y_te, reg=cca_reg)
            r2_out = ridge_r2_score(x_tr, y_tr, x_te, y_te, alpha=ridge_alpha)
            continuous_res[feat_name] = {
                "mean_cca": cca_out["mean_cca"],
                "pwcca": cca_out["pwcca"],
                "mean_r2": r2_out["mean_r2"],
                "median_r2": r2_out["median_r2"],
                "variance_weighted_r2": r2_out["variance_weighted_r2"],
                "n_eval_frames": cca_out["n_frames"],
            }

        # Utterance-level mean pooling matches ConformerKWS classifier head.
        pooled = disc_taps[tap_key].mean(axis=1)
        emb_tr = pooled[:disc_train_len]
        emb_te = pooled[disc_train_len:]

        word_res = linear_probe_with_control(
            emb_tr,
            y_word_tr,
            emb_te,
            y_word_te,
            ctrl_word_tr,
            ctrl_word_te,
            seed=seed,
        )
        spk_res = linear_probe_with_control(
            emb_tr,
            y_spk_tr,
            emb_te,
            y_spk_te,
            ctrl_spk_tr,
            ctrl_spk_te,
            seed=seed,
        )
        layer_results[tap_key] = {
            "continuous": continuous_res,
            "word_probe": word_res,
            "speaker_probe": spk_res,
        }
    return layer_results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Execute Experiment 3 layer-wise probing and write JSON summary."""
    args = parse_args(argv)
    seed_everything(int(args.seed))
    t0 = time.perf_counter()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    train_mod = _load_train_conformer()
    num_classes = ckpt.get("num_classes")
    model = train_mod.build_conformer_from_config(cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])

    device = get_device(args.device)
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    gsc_dir = Path(cfg["paths"]["gsc_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    assert_speaker_disjoint(manifest_df)
    split_df = manifest_df[manifest_df["split"] == args.split].reset_index(
        drop=True
    )
    split_int16 = build_or_load_split_cache(
        manifest_df, split=args.split, gsc_dir=gsc_dir, cache_dir=cache_dir
    )

    # 1. Continuous DSP probing subset (50/50 train/test split for Ridge & CCA).
    cca_indices = _stratified_clip_indices(
        split_df, max_clips=int(args.max_cca_clips), seed=int(args.seed)
    )
    cca_wavs = split_int16[cca_indices].astype(np.float32) / 32768.0
    rng = np.random.default_rng(int(args.seed))
    cca_perm = rng.permutation(len(cca_indices))
    n_cca_tr = max(1, len(cca_indices) // 2)
    cca_train_mask = np.zeros(len(cca_indices), dtype=bool)
    cca_train_mask[cca_perm[:n_cca_tr]] = True
    cca_test_mask = ~cca_train_mask
    classical_targets = extract_classical_targets(cca_wavs)

    # 2. Discrete Word-ID & Speaker-ID within-split partition.
    tr_idx, te_idx, selected_speakers = build_within_split_speaker_partition(
        split_df,
        min_clips_per_speaker=int(args.min_clips_per_speaker),
        max_speakers=int(args.max_speakers),
        train_frac=0.7,
        seed=int(args.seed),
    )
    disc_indices = np.concatenate([tr_idx, te_idx])
    disc_wavs = split_int16[disc_indices].astype(np.float32) / 32768.0
    disc_train_len = int(len(tr_idx))

    spk_to_idx = {spk: i for i, spk in enumerate(selected_speakers)}
    tr_df = split_df.iloc[tr_idx]
    te_df = split_df.iloc[te_idx]

    y_word_tr = tr_df["label_35"].to_numpy(dtype=np.int64)
    y_word_te = te_df["label_35"].to_numpy(dtype=np.int64)
    y_spk_tr = np.asarray(
        [spk_to_idx[s] for s in tr_df["speaker_id"]], dtype=np.int64
    )
    y_spk_te = np.asarray(
        [spk_to_idx[s] for s in te_df["speaker_id"]], dtype=np.int64
    )

    # Cross-factor control tasks (Hewitt & Liang selectivity):
    # - Word control maps each speaker -> random word class (measures speaker
    #   leakage into a word-ID linear probe).
    # - Speaker control maps each word -> random speaker class (measures word
    #   leakage into a speaker-ID linear probe).
    ctrl_rng = np.random.default_rng(int(args.seed) + 777)
    n_word_classes = int(len(np.unique(np.concatenate([y_word_tr, y_word_te]))))
    n_spk_classes = len(selected_speakers)
    spk_to_rand_word = ctrl_rng.integers(
        0, max(1, n_word_classes), size=n_spk_classes
    )
    unique_words = sorted(
        np.unique(np.concatenate([y_word_tr, y_word_te])).tolist()
    )
    word_to_rand_spk = {
        int(w): int(ctrl_rng.integers(0, max(1, n_spk_classes)))
        for w in unique_words
    }
    ctrl_word_tr = spk_to_rand_word[y_spk_tr]
    ctrl_word_te = spk_to_rand_word[y_spk_te]
    ctrl_spk_tr = np.asarray(
        [word_to_rand_spk[int(w)] for w in y_word_tr], dtype=np.int64
    )
    ctrl_spk_te = np.asarray(
        [word_to_rand_spk[int(w)] for w in y_word_te], dtype=np.int64
    )

    trained_layers = _probe_single_model(
        model=model,
        cca_wavs=cca_wavs,
        cca_train_mask=cca_train_mask,
        cca_test_mask=cca_test_mask,
        classical_targets=classical_targets,
        disc_wavs=disc_wavs,
        disc_train_len=disc_train_len,
        y_word_tr=y_word_tr,
        y_word_te=y_word_te,
        ctrl_word_tr=ctrl_word_tr,
        ctrl_word_te=ctrl_word_te,
        y_spk_tr=y_spk_tr,
        y_spk_te=y_spk_te,
        ctrl_spk_tr=ctrl_spk_tr,
        ctrl_spk_te=ctrl_spk_te,
        device=device,
        batch_size=int(args.batch_size),
        cca_reg=float(args.cca_reg),
        ridge_alpha=float(args.ridge_alpha),
        seed=int(args.seed),
    )

    random_layers: dict[str, Any] | None = None
    if args.include_random_baseline:
        seed_everything(int(args.seed) + 1000)
        rand_model = train_mod.build_conformer_from_config(
            cfg, num_classes=num_classes
        )
        random_layers = _probe_single_model(
            model=rand_model,
            cca_wavs=cca_wavs,
            cca_train_mask=cca_train_mask,
            cca_test_mask=cca_test_mask,
            classical_targets=classical_targets,
            disc_wavs=disc_wavs,
            disc_train_len=disc_train_len,
            y_word_tr=y_word_tr,
            y_word_te=y_word_te,
            ctrl_word_tr=ctrl_word_tr,
            ctrl_word_te=ctrl_word_te,
            y_spk_tr=y_spk_tr,
            y_spk_te=y_spk_te,
            ctrl_spk_tr=ctrl_spk_tr,
            ctrl_spk_te=ctrl_spk_te,
            device=device,
            batch_size=int(args.batch_size),
            cca_reg=float(args.cca_reg),
            ridge_alpha=float(args.ridge_alpha),
            seed=int(args.seed),
        )

    if args.output_dir is not None:
        out_dir = args.output_dir
    else:
        run_dir = args.checkpoint.resolve().parent.parent
        out_dir = run_dir / f"probing_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "model_name": str(
            ckpt.get("model_name")
            or cfg.get("experiment", {}).get("name", "conformer")
        ),
        "frontend": str(cfg["model"].get("frontend", "log_mel")),
        "split": str(args.split),
        "device": str(device),
        "seed": int(args.seed),
        "n_cca_clips": int(len(cca_indices)),
        "n_cca_train_clips": int(np.sum(cca_train_mask)),
        "n_cca_test_clips": int(np.sum(cca_test_mask)),
        "n_discrete_speakers": int(len(selected_speakers)),
        "n_discrete_train_clips": int(len(tr_idx)),
        "n_discrete_test_clips": int(len(te_idx)),
        "cca_reg": float(args.cca_reg),
        "ridge_alpha": float(args.ridge_alpha),
        "wall_sec": float(time.perf_counter() - t0),
        "layers": trained_layers,
        "random_baseline_layers": random_layers,
    }
    out_path = out_dir / "probing_summary.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    console = Console()
    table = Table(
        title=f"Exp 3 Probing — {summary['model_name']} ({args.split})"
    )
    table.add_column("Tap", style="bold")
    table.add_column("MFCC PWCCA", justify="right")
    table.add_column("PLP PWCCA", justify="right")
    table.add_column("LPCC PWCCA", justify="right")
    table.add_column("Word Acc (Sel)", justify="right")
    table.add_column("Spk Acc (Sel)", justify="right")
    for tap_key, res in trained_layers.items():
        c = res["continuous"]
        w = res["word_probe"]
        s = res["speaker_probe"]
        table.add_row(
            tap_key,
            f"{c['mfcc']['pwcca']:.3f}",
            f"{c['plp']['pwcca']:.3f}",
            f"{c['lpcc']['pwcca']:.3f}",
            f"{w['task_acc'] * 100:.1f}% ({w['selectivity'] * 100:+.1f})",
            f"{s['task_acc'] * 100:.1f}% ({s['selectivity'] * 100:+.1f})",
        )
    console.print(table)
    return summary


if __name__ == "__main__":
    main()
