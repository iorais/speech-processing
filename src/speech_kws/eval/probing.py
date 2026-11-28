"""Layer-wise representation probing: CCA/PWCCA, Ridge R^2, and linear probes.

Implements Experiment 3 representation analysis for Conformer KWS models:
1. Continuous classical DSP targets (MFCC, PLP, LPCC) via scale-invariant
   regularized CCA / Projection-Weighted CCA (Morcos et al., 2018;
   Pasad et al., 2021) and out-of-sample Ridge R^2.
2. Discrete utterance targets (Word ID and Speaker ID) via L2-regularized
   linear probes paired with cross-factor control tasks for selectivity
   (Hewitt & Liang, 2019).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from speech_kws.features.classical import extract_lpcc, extract_plp
from speech_kws.features.mfcc import extract_mfcc_39
from speech_kws.models.conformer import ConformerActivationTap, ConformerKWS

TAP_KEYS: tuple[str, ...] = (
    "frontend",
    "layer_0_mhsa",
    "layer_0_conv",
    "layer_1_mhsa",
    "layer_1_conv",
    "layer_2_mhsa",
    "layer_2_conv",
    "layer_3_mhsa",
    "layer_3_conv",
)


def _inv_sqrt_psd(cov: np.ndarray, min_eig: float = 1e-12) -> np.ndarray:
    """Compute symmetric inverse square root of a PSD matrix in float64."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    clamped = np.maximum(eigvals, min_eig)
    inv_sqrt = 1.0 / np.sqrt(clamped)
    return (eigvecs * inv_sqrt[None, :]) @ eigvecs.T


def regularized_cca_pwcca(
    x: np.ndarray,
    y: np.ndarray,
    reg: float = 1e-4,
) -> dict[str, Any]:
    """Compute regularized CCA and Projection-Weighted CCA (PWCCA).

    Args:
        x: Representation matrix of shape ``(N, d_x)``.
        y: Classical feature target matrix of shape ``(N, d_y)``.
        reg: Relative ridge regularization factor added to diagonal covariances.

    Returns:
        Dictionary with ``mean_cca``, ``pwcca``, ``canonical_corrs``,
        ``n_frames``, ``dim_x``, and ``dim_y``.
    """
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.ndim != 2 or y64.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays for CCA, got {x64.shape} and {y64.shape}."
        )
    if x64.shape[0] != y64.shape[0] or x64.shape[0] < 2:
        raise ValueError(
            f"Mismatched or too few samples: {x64.shape[0]} vs {y64.shape[0]}."
        )
    if not (np.all(np.isfinite(x64)) and np.all(np.isfinite(y64))):
        raise ValueError("CCA inputs must be finite (no NaN or Inf).")

    n_samples, d_x = x64.shape
    d_y = y64.shape[1]

    xc = x64 - x64.mean(axis=0, keepdims=True)
    yc = y64 - y64.mean(axis=0, keepdims=True)

    denom = float(n_samples)
    cov_xx = (xc.T @ xc) / denom
    cov_yy = (yc.T @ yc) / denom
    cov_xy = (xc.T @ yc) / denom

    reg_x = reg * max(float(np.mean(np.diag(cov_xx))), 1e-6)
    reg_y = reg * max(float(np.mean(np.diag(cov_yy))), 1e-6)
    cov_xx_reg = cov_xx + reg_x * np.eye(d_x, dtype=np.float64)
    cov_yy_reg = cov_yy + reg_y * np.eye(d_y, dtype=np.float64)

    inv_sqrt_x = _inv_sqrt_psd(cov_xx_reg)
    inv_sqrt_y = _inv_sqrt_psd(cov_yy_reg)

    mat = inv_sqrt_x @ cov_xy @ inv_sqrt_y
    _u, s_vals, vt = np.linalg.svd(mat, full_matrices=False)
    corrs = np.clip(s_vals, 0.0, 1.0)

    # PWCCA weights in target space Y: project Y onto orthonormal canonical
    # variates h_i = yc @ (inv_sqrt_y @ v_i), then weight rho_i by
    # sum_j |<y_j, h_i / ||h_i||>| (Morcos et al., 2018).
    v_dirs = inv_sqrt_y @ vt.T  # (d_y, k)
    h_vars = yc @ v_dirs  # (N, k)
    h_norms = np.linalg.norm(h_vars, axis=0, keepdims=True)
    valid = h_norms[0] > 1e-12
    weights = np.zeros(len(corrs), dtype=np.float64)
    if np.any(valid):
        h_unit = h_vars[:, valid] / h_norms[:, valid]
        proj = np.abs(yc.T @ h_unit)  # (d_y, k_valid)
        weights[valid] = proj.sum(axis=0)
    w_sum = float(weights.sum())
    if w_sum > 1e-12:
        weights /= w_sum
        pwcca = float(np.sum(weights * corrs))
    else:
        pwcca = float(np.mean(corrs))

    return {
        "mean_cca": float(np.mean(corrs)),
        "pwcca": pwcca,
        "canonical_corrs": [float(v) for v in corrs],
        "n_frames": int(n_samples),
        "dim_x": int(d_x),
        "dim_y": int(d_y),
    }


def ridge_r2_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 10.0,
) -> dict[str, float]:
    """Fit closed-form Ridge regression and return out-of-sample R^2 metrics.

    Args:
        x_train: Training representation frames ``(N_train, d_x)``.
        y_train: Training continuous target frames ``(N_train, d_y)``.
        x_test: Held-out representation frames ``(N_test, d_x)``.
        y_test: Held-out continuous target frames ``(N_test, d_y)``.
        alpha: L2 regularization strength.

    Returns:
        Dictionary with ``mean_r2``, ``median_r2``, and
        ``variance_weighted_r2``.
    """
    xtr = np.asarray(x_train, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    xte = np.asarray(x_test, dtype=np.float64)
    yte = np.asarray(y_test, dtype=np.float64)

    x_mean = xtr.mean(axis=0, keepdims=True)
    x_std = xtr.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    xtr_z = (xtr - x_mean) / x_std
    xte_z = (xte - x_mean) / x_std

    y_mean = ytr.mean(axis=0, keepdims=True)
    ytr_c = ytr - y_mean

    d_x = xtr_z.shape[1]
    lhs = (xtr_z.T @ xtr_z) + float(alpha) * np.eye(d_x, dtype=np.float64)
    rhs = xtr_z.T @ ytr_c
    weights = np.linalg.solve(lhs, rhs)
    y_pred = (xte_z @ weights) + y_mean

    ss_res = np.sum((yte - y_pred) ** 2, axis=0)
    ss_tot = np.sum((yte - yte.mean(axis=0, keepdims=True)) ** 2, axis=0)
    valid = ss_tot > 1e-12
    if not np.any(valid):
        return {
            "mean_r2": 0.0,
            "median_r2": 0.0,
            "variance_weighted_r2": 0.0,
        }
    r2_per_dim = 1.0 - (ss_res[valid] / ss_tot[valid])
    vw_r2 = 1.0 - (float(np.sum(ss_res[valid])) / float(np.sum(ss_tot[valid])))
    return {
        "mean_r2": float(np.mean(r2_per_dim)),
        "median_r2": float(np.median(r2_per_dim)),
        "variance_weighted_r2": float(vw_r2),
    }


def _fit_linear_accuracy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    c_reg: float = 1.0,
    max_iter: int = 500,
    seed: int = 42,
) -> float:
    """Fit StandardScaler + L2 LogisticRegression and return test accuracy."""
    uniq = np.unique(y_train)
    if len(uniq) < 2:
        return float(np.mean(y_test == uniq[0])) if len(uniq) == 1 else 0.0
    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(np.asarray(x_train, dtype=np.float64))
    xte_s = scaler.transform(np.asarray(x_test, dtype=np.float64))
    clf = LogisticRegression(
        C=float(c_reg),
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    clf.fit(xtr_s, np.asarray(y_train, dtype=np.int64))
    preds = clf.predict(xte_s)
    return float(np.mean(preds == np.asarray(y_test, dtype=np.int64)))


def linear_probe_with_control(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ctrl_train: np.ndarray,
    ctrl_test: np.ndarray,
    c_reg: float = 1.0,
    max_iter: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate linear probe accuracy and control-task selectivity.

    Args:
        x_train: Utterance-level training embeddings ``(N_train, D)``.
        y_train: True discrete labels for training.
        x_test: Utterance-level test embeddings ``(N_test, D)``.
        y_test: True discrete labels for testing.
        ctrl_train: Control-task discrete labels for training.
        ctrl_test: Control-task discrete labels for testing.
        c_reg: Inverse L2 regularization strength for LogisticRegression.
        max_iter: Maximum solver iterations.
        seed: Random seed.

    Returns:
        Dictionary with ``task_acc``, ``control_acc``, ``selectivity``,
        ``chance_acc``, and ``n_classes``.
    """
    task_acc = _fit_linear_accuracy(
        x_train,
        y_train,
        x_test,
        y_test,
        c_reg=c_reg,
        max_iter=max_iter,
        seed=seed,
    )
    control_acc = _fit_linear_accuracy(
        x_train,
        ctrl_train,
        x_test,
        ctrl_test,
        c_reg=c_reg,
        max_iter=max_iter,
        seed=seed,
    )
    n_classes = int(len(np.unique(np.concatenate([y_train, y_test]))))
    chance_acc = 1.0 / max(1, n_classes)
    return {
        "task_acc": float(task_acc),
        "control_acc": float(control_acc),
        "selectivity": float(task_acc - control_acc),
        "chance_acc": float(chance_acc),
        "n_classes": float(n_classes),
    }


def build_within_split_speaker_partition(
    split_df: pd.DataFrame,
    min_clips_per_speaker: int = 8,
    max_speakers: int = 40,
    train_frac: float = 0.7,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Split utterances per speaker within a held-out split for probing.

    Because train/val/test are speaker-disjoint, Speaker-ID probing evaluates
    held-out utterances from unseen speakers within ``val`` or ``test``.

    Args:
        split_df: Manifest DataFrame for a single split (reset-indexed).
        min_clips_per_speaker: Minimum clips required for a speaker to qualify.
        max_speakers: Maximum number of speakers to retain (top by clip count).
        train_frac: Fraction of each speaker's clips assigned to probe train.
        seed: Deterministic RNG seed.

    Returns:
        Tuple ``(train_indices, test_indices, selected_speakers)`` indexing
        positional rows of ``split_df``.
    """
    if min_clips_per_speaker < 2:
        raise ValueError("min_clips_per_speaker must be >= 2.")
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}.")

    counts = split_df["speaker_id"].value_counts()
    eligible = [
        (str(spk), int(cnt))
        for spk, cnt in counts.items()
        if int(cnt) >= min_clips_per_speaker
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = [spk for spk, _ in eligible[:max_speakers]]
    if not selected:
        raise ValueError(
            f"No speakers found with >= {min_clips_per_speaker} clips."
        )

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for spk in selected:
        rows = np.flatnonzero(split_df["speaker_id"].to_numpy() == spk)
        perm = rng.permutation(rows)
        n_train = int(round(len(perm) * train_frac))
        n_train = max(1, min(len(perm) - 1, n_train))
        train_idx.extend(int(i) for i in perm[:n_train])
        test_idx.extend(int(i) for i in perm[n_train:])

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
        selected,
    )


def get_tap_keys(model: ConformerKWS) -> tuple[str, ...]:
    """Return ordered tap keys (frontend + post-MHSA/post-Conv per layer)."""
    keys: list[str] = ["frontend"]
    n_layers = len(model.conformer.conformer_layers)
    for idx in range(n_layers):
        keys.append(f"layer_{idx}_mhsa")
        keys.append(f"layer_{idx}_conv")
    return tuple(keys)


def extract_conformer_taps(
    model: ConformerKWS,
    waveforms: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Extract frontend and all Conformer layer taps for ``(N, L)`` audio.

    Args:
        model: ``ConformerKWS`` model (placed in eval mode).
        waveforms: Float32 waveform array of shape ``(N, L)``.
        device: Target PyTorch device.
        batch_size: Inference batch size.

    Returns:
        Dictionary mapping each tap key (``frontend``, ``layer_i_mhsa``,
        ``layer_i_conv``) to a float32 array of shape ``(N, T, D)``.
    """
    wav_arr = np.asarray(waveforms, dtype=np.float32)
    if wav_arr.ndim != 2 or wav_arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D waveforms, got {wav_arr.shape}."
        )

    tap_keys = get_tap_keys(model)
    model = model.to(device)
    model.eval()
    collected: dict[str, list[np.ndarray]] = {key: [] for key in tap_keys}

    fe_holder: dict[str, torch.Tensor] = {}

    def _fe_hook(
        _module: torch.nn.Module,
        _inputs: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        fe_holder["frontend"] = output.detach().cpu().float().contiguous()

    fe_handle = model.frontend.register_forward_hook(_fe_hook)
    try:
        with (
            torch.inference_mode(),
            ConformerActivationTap(model, detach_to_cpu=True) as tap,
        ):
            for start in range(0, wav_arr.shape[0], batch_size):
                batch = torch.from_numpy(
                    np.ascontiguousarray(wav_arr[start : start + batch_size])
                ).to(device)
                _ = model(batch, spec_augment=None)
                collected["frontend"].append(fe_holder["frontend"].numpy())
                for key in tap_keys[1:]:
                    collected[key].append(tap.activations[key].float().numpy())
    finally:
        fe_handle.remove()

    return {
        key: np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        for key, chunks in collected.items()
    }


def extract_classical_targets(waveforms: np.ndarray) -> dict[str, np.ndarray]:
    """Extract frame-aligned MFCC (39), PLP (13), and LPCC (16) targets.

    Args:
        waveforms: Float32 waveform array of shape ``(N, L)``.

    Returns:
        Dictionary with keys ``'mfcc'``, ``'plp'``, and ``'lpcc'``, each of
        shape ``(N, T, D_feat)`` in float32.
    """
    wav_arr = np.asarray(waveforms, dtype=np.float32)
    if wav_arr.ndim != 2 or wav_arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D waveforms, got {wav_arr.shape}."
        )

    mfcc_list = [extract_mfcc_39(w) for w in wav_arr]
    plp_list = [extract_plp(w) for w in wav_arr]
    lpcc_list = [extract_lpcc(w) for w in wav_arr]
    return {
        "mfcc": np.stack(mfcc_list, axis=0).astype(np.float32),
        "plp": np.stack(plp_list, axis=0).astype(np.float32),
        "lpcc": np.stack(lpcc_list, axis=0).astype(np.float32),
    }
