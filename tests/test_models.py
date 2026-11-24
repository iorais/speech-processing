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
    SinusoidalPositionalEncoding,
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


def test_frontend_parity_on_empty_batch_and_short_waveforms() -> None:
    log_mel = LogMelFrontend()
    sinc = SincNetFrontend(init_mode="mel")

    empty_batch = torch.zeros(0, CLIP_SAMPLES)
    out_mel_empty = log_mel(empty_batch)
    out_sinc_empty = sinc(empty_batch)
    assert tuple(out_mel_empty.shape) == (0, 101, 80)
    assert tuple(out_sinc_empty.shape) == (0, 101, 80)

    with pytest.raises(ValueError, match="non-zero"):
        log_mel(torch.zeros(2, 0))

    for length, expected_t in ((1, 1), (160, 2), (256, 2)):
        wav = torch.randn(2, length)
        mel_out = log_mel(wav)
        sinc_out = sinc(wav)
        assert tuple(mel_out.shape) == (2, expected_t, 80)
        assert tuple(sinc_out.shape) == (2, expected_t, 80)
        assert torch.isfinite(mel_out).all()
        assert torch.isfinite(sinc_out).all()

    with pytest.raises(ValueError, match="f_max - f_min > min_bw"):
        SincNetFrontend(f_min=5000.0, f_max=5020.0, min_bw=50.0)


def test_positional_encoding_and_conformer_edge_shapes() -> None:
    pos_odd = SinusoidalPositionalEncoding(d_model=39, max_len=16)
    x_odd = torch.zeros(2, 10, 39)
    out_odd = pos_odd(x_odd)
    assert tuple(out_odd.shape) == (2, 10, 39)
    assert torch.isfinite(out_odd).all()

    x_long = torch.zeros(1, 626, 39)
    out_long = pos_odd(x_long)
    assert tuple(out_long.shape) == (1, 626, 39)
    assert torch.isfinite(out_long).all()

    model = ConformerKWS(frontend=SincNetFrontend(), num_classes=35)
    model.eval()
    with torch.no_grad():
        assert tuple(model(torch.zeros(0, CLIP_SAMPLES)).shape) == (0, 35)
        long_logits = model(torch.zeros(1, 100_000))
    assert tuple(long_logits.shape) == (1, 35)
    assert torch.isfinite(long_logits).all()
