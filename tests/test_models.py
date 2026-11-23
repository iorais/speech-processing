"""Unit tests for SincNet bounds, Conformer parity, and activation taps."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from speech_kws.data import CLIP_SAMPLES
from speech_kws.models import (
    ConformerActivationTap,
    ConformerKWS,
    LogMelFrontend,
    SincNetFrontend,
)


def test_sincnet_monotonic_cutoffs_and_passband() -> None:
    sinc_mel = SincNetFrontend(init_mode="mel")
    sinc_lin = SincNetFrontend(init_mode="linear")

    f1_mel, f2_mel = sinc_mel.get_cutoffs_hz()
    f1_lin, f2_lin = sinc_lin.get_cutoffs_hz()
    assert torch.all(f1_mel >= sinc_mel.f_min)
    assert torch.all(f2_mel - f1_mel >= sinc_mel.min_bw - 1e-3)
    assert torch.all(f2_mel <= sinc_mel.f_max)

    # Linear init should have higher mean center frequency than Mel init
    lin_center_hz = float((0.5 * (f1_lin + f2_lin)).detach().mean())
    mel_center_hz = float((0.5 * (f1_mel + f2_mel)).detach().mean())
    assert lin_center_hz > mel_center_hz

    # Extreme alpha/beta values must still respect monotonic constraints
    with torch.no_grad():
        sinc_mel.alpha.fill_(-50.0)
        sinc_mel.beta.fill_(50.0)
        f1_ext, f2_ext = sinc_mel.get_cutoffs_hz()
        assert torch.all(f1_ext >= sinc_mel.f_min)
        assert torch.all(f2_ext <= sinc_mel.f_max)
        assert torch.all(f2_ext > f1_ext)

    # Passband peak response for mid-band filters should be near 1.0
    sinc_fresh = SincNetFrontend(init_mode="linear")
    mag = sinc_fresh.frequency_responses(n_fft=2048)
    assert mag.shape == (80, 1025)
    assert float(np.median(mag.max(axis=1))) > 0.7


def test_sincnet_gradients_and_optimizer_groups() -> None:
    frontend = SincNetFrontend(init_mode="mel")
    model = ConformerKWS(frontend=frontend, num_classes=35)
    groups = model.parameter_groups(weight_decay=1e-2)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == pytest.approx(1e-2)
    assert groups[1]["weight_decay"] == pytest.approx(0.0)
    assert len(groups[1]["params"]) == 2

    x = torch.randn(4, CLIP_SAMPLES)
    logits = model(x)
    loss = logits.pow(2).mean()
    loss.backward()

    for p in frontend.cutoff_parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0.0


def test_conformer_backbone_parity_and_activation_taps() -> None:
    mel_model = ConformerKWS(frontend=LogMelFrontend(), num_classes=35)
    sinc_model = ConformerKWS(
        frontend=SincNetFrontend(init_mode="mel"), num_classes=35
    )

    assert (
        mel_model.backbone_parameter_count()
        == sinc_model.backbone_parameter_count()
    )
    assert 360_000 <= mel_model.backbone_parameter_count() <= 370_000
    assert mel_model.frontend_parameter_count() == 0
    assert sinc_model.frontend_parameter_count() == 160

    x = torch.randn(3, CLIP_SAMPLES)
    mel_model.eval()
    with (
        torch.no_grad(),
        ConformerActivationTap(mel_model, detach_to_cpu=True) as tap,
    ):
        logits = mel_model(x)

    assert tuple(logits.shape) == (3, 35)
    expected = {
        f"layer_{i}_{mod}" for i in range(4) for mod in ("mhsa", "conv")
    }
    assert set(tap.activations.keys()) == expected
    for key, act in tap.activations.items():
        assert tuple(act.shape) == (3, 101, 80), (
            f"Bad tap shape for {key}: {act.shape}"
        )
        assert torch.isfinite(act).all()


def test_mps_forward_backward_smoke() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available in current execution environment.")
    device = torch.device("mps")
    model = ConformerKWS(frontend=SincNetFrontend(), num_classes=35).to(device)
    x = torch.randn(2, CLIP_SAMPLES, device=device)
    logits = model(x)
    loss = logits.sum()
    loss.backward()
    assert tuple(logits.shape) == (2, 35)
    assert torch.isfinite(loss).item()
