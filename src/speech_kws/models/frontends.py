"""Acoustic front-end modules: fixed Log-Mel and learnable SincNet."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from speech_kws.data.constants import SAMPLE_RATE


def _hz_to_mel(freq_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freq_hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


class LogMelFrontend(nn.Module):
    """Fixed 80-bin Log-Mel filterbank yielding centered (B, 101, 80) frames."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 50.0,
        f_max: float = 8000.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.n_mels = n_mels
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
            center=True,
            pad_mode="reflect",
            mel_scale="htk",
            norm=None,
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Convert (B, L) raw waveforms into (B, T, n_mels) Log-Mel features."""
        n_samples = int(waveforms.size(1))
        if n_samples == 0:
            raise ValueError("Input waveforms must have non-zero time length.")
        expected_frames = (n_samples // self.melspec.hop_length) + 1
        if waveforms.size(0) == 0:
            return waveforms.new_empty(
                (0, expected_frames, self.n_mels), dtype=torch.float32
            )

        # Execute STFT in float32 for numerical stability under mixed precision
        with torch.amp.autocast(
            device_type=waveforms.device.type, enabled=False
        ):
            wav_f32 = waveforms.float()
            min_reflect_len = (self.melspec.n_fft // 2) + 1
            if n_samples < min_reflect_len:
                wav_f32 = F.pad(wav_f32, (0, min_reflect_len - n_samples))
                mel = self.melspec(wav_f32)[..., :expected_frames]
            else:
                mel = self.melspec(wav_f32)
            log_mel = torch.log(mel.clamp_min(0.0) + self.eps)
        return log_mel.transpose(1, 2).contiguous()


class SincNetFrontend(nn.Module):
    """Learnable SincNet bandpass filterbank parity-matched to Log-Mel.

    Uses exact stride=1 real Conv1d(K=401) -> power (y^2) -> centered
    AvgPool1d(400, 160, pad=200) -> log(x + eps), matching Log-Mel's
    101-frame temporal alignment and dynamic compression.
    """

    def __init__(
        self,
        n_filters: int = 80,
        kernel_size: int = 401,
        sample_rate: int = SAMPLE_RATE,
        f_min: float = 50.0,
        f_max: float = 7950.0,
        min_bw: float = 50.0,
        pool_kernel: int = 400,
        hop_length: int = 160,
        init_mode: str = "mel",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(
                f"SincNet kernel_size must be odd, got {kernel_size}."
            )
        if init_mode not in ("mel", "linear"):
            raise ValueError(
                f"Unsupported init_mode {init_mode!r}; use 'mel' or 'linear'."
            )

        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.min_bw = float(min_bw)
        if self.f_max - self.f_min <= self.min_bw:
            raise ValueError(
                f"SincNet requires f_max - f_min > min_bw, got "
                f"f_min={self.f_min}, f_max={self.f_max}, min_bw={self.min_bw}."
            )
        self.pool_kernel = pool_kernel
        self.hop_length = hop_length
        self.init_mode = init_mode
        self.eps = eps

        alpha_init, beta_init = self._compute_initial_logits(init_mode)
        self.alpha = nn.Parameter(alpha_init)
        self.beta = nn.Parameter(beta_init)

        half = (kernel_size - 1) // 2
        n_grid = torch.arange(-half, half + 1, dtype=torch.float32)
        hamming = torch.hamming_window(
            kernel_size, periodic=False, dtype=torch.float32
        )
        self.register_buffer("n_grid", n_grid)
        self.register_buffer("hamming", hamming)

    def _compute_initial_logits(
        self, init_mode: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if init_mode == "mel":
            mel_pts = np.linspace(
                _hz_to_mel(np.array([self.f_min]))[0],
                _hz_to_mel(np.array([self.f_max]))[0],
                self.n_filters + 2,
            )
            hz_pts = _mel_to_hz(mel_pts)
            f1_hz = hz_pts[:-2]
            f2_hz = np.maximum(hz_pts[2:], f1_hz + self.min_bw + 1.0)
        else:
            edges = np.linspace(self.f_min, self.f_max, self.n_filters + 1)
            f1_hz = edges[:-1]
            f2_hz = np.maximum(edges[1:], f1_hz + self.min_bw + 1.0)

        f1_hz = np.clip(
            f1_hz, self.f_min + 1e-2, self.f_max - self.min_bw - 1e-2
        )
        f2_hz = np.clip(f2_hz, f1_hz + self.min_bw + 1e-2, self.f_max - 1e-2)

        span1 = max(self.f_max - self.f_min - self.min_bw, 1e-3)
        u1 = np.clip((f1_hz - self.f_min) / span1, 1e-4, 1.0 - 1e-4)
        f1_eff = self.f_min + u1 * span1

        span2 = np.maximum(self.f_max - f1_eff - self.min_bw, 1e-3)
        u2 = np.clip((f2_hz - f1_eff - self.min_bw) / span2, 1e-4, 1.0 - 1e-4)

        alpha = torch.logit(torch.tensor(u1, dtype=torch.float32))
        beta = torch.logit(torch.tensor(u2, dtype=torch.float32))
        return alpha, beta

    def get_cutoffs_hz(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return monotonically ordered bandpass cutoffs (f1, f2) in Hz."""
        span1 = self.f_max - self.f_min - self.min_bw
        f1 = self.f_min + torch.sigmoid(self.alpha.float()) * span1
        span2 = self.f_max - f1 - self.min_bw
        f2 = f1 + self.min_bw + torch.sigmoid(self.beta.float()) * span2
        return f1, f2

    def build_filters(self) -> torch.Tensor:
        """Synthesize (n_filters, kernel_size) Hamming-windowed sinc kernels."""
        f1, f2 = self.get_cutoffs_hz()
        f1_n = (f1 / self.sample_rate).unsqueeze(1)
        f2_n = (f2 / self.sample_rate).unsqueeze(1)
        n = self.n_grid.unsqueeze(0)

        low2 = 2.0 * f2_n * torch.sinc(2.0 * f2_n * n)
        low1 = 2.0 * f1_n * torch.sinc(2.0 * f1_n * n)
        bandpass = (low2 - low1) * self.hamming.unsqueeze(0)
        return bandpass

    def cutoff_parameters(self) -> list[nn.Parameter]:
        """Return cutoff parameters (assigned weight_decay=0.0 in optimizer)."""
        return [self.alpha, self.beta]

    @torch.no_grad()
    def frequency_responses(self, n_fft: int = 4096) -> np.ndarray:
        """Compute magnitude responses (n_filters, n_fft // 2 + 1) on CPU."""
        with torch.amp.autocast(device_type="cpu", enabled=False):
            filters = (
                self.build_filters().detach().cpu().numpy().astype(np.float64)
            )
        spec = np.fft.rfft(filters, n=n_fft, axis=-1)
        return np.abs(spec).astype(np.float64)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Convert (B, L) raw waveforms to (B, 101, n_filters) log-power."""
        # Compute cutoffs & kernels in FP32 to avoid FP16 precision collapse.
        with torch.amp.autocast(
            device_type=waveforms.device.type, enabled=False
        ):
            filters = self.build_filters()

        x = waveforms.unsqueeze(1)
        weight = filters.unsqueeze(1).to(dtype=x.dtype)
        filtered = F.conv1d(
            x, weight, bias=None, stride=1, padding=self.kernel_size // 2
        )
        power = filtered.pow(2)
        pooled = F.avg_pool1d(
            power,
            kernel_size=self.pool_kernel,
            stride=self.hop_length,
            padding=self.pool_kernel // 2,
        )
        # Compute log compression in FP32
        log_power = torch.log(pooled.float().clamp_min(0.0) + self.eps)
        return log_power.transpose(1, 2).contiguous()


def build_mel_init_responses(
    n_fft: int = 4096, **kwargs: float | int
) -> np.ndarray:
    """Return Mel-initialized SincNet magnitude frequency responses."""
    fe = SincNetFrontend(init_mode="mel", **kwargs)  # type: ignore[arg-type]
    return fe.frequency_responses(n_fft=n_fft)


def hz_band_centers(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """Compute geometric/arithmetic center frequencies of bandpass filters."""
    return 0.5 * (f1 + f2)


def expected_sinc_transition_hz(
    kernel_size: int, sample_rate: int = SAMPLE_RATE
) -> float:
    """Approximate Hamming transition bandwidth (~3.3 * fs / K)."""
    return float(3.3 * sample_rate / max(kernel_size, 1))


def mel_scale_points(
    n_filters: int = 80, f_min: float = 50.0, f_max: float = 7950.0
) -> np.ndarray:
    """Return Mel-spaced center frequencies in Hz."""
    mel_pts = np.linspace(
        _hz_to_mel(np.array([f_min]))[0],
        _hz_to_mel(np.array([f_max]))[0],
        n_filters + 2,
    )
    return _mel_to_hz(mel_pts[1:-1])
