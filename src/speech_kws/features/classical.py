"""Centered frame-aligned classical speech features: LPCC and PLP."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.linalg import solve_toeplitz

from speech_kws.data.constants import SAMPLE_RATE


def _frame_signal_centered(
    waveform: np.ndarray,
    win_length: int = 400,
    hop_length: int = 160,
) -> np.ndarray:
    """Reflect-pad and slice signal into centered 101-frame windows."""
    wav = np.asarray(waveform, dtype=np.float64)
    pad = win_length // 2
    padded = np.pad(wav, pad_width=pad, mode="reflect")
    frames = librosa.util.frame(
        padded, frame_length=win_length, hop_length=hop_length
    )
    return frames.T  # (n_frames, win_length)


def _lpc_to_cepstrum(
    lpc_poly: np.ndarray,
    n_ceps: int,
    include_c0: bool = False,
    gain_var: float = 1.0,
) -> np.ndarray:
    """Convert all-pole denominator polynomial [1, a_1, ..., a_p] to LPCC."""
    order = len(lpc_poly) - 1
    alpha = -lpc_poly[1:]  # positive predictor weights a_k = -lpc_poly[k]
    c = np.zeros(n_ceps, dtype=np.float64)
    start_idx = 1 if include_c0 else 0
    if include_c0:
        c[0] = np.log(max(gain_var, 1e-12))

    max_m = n_ceps - 1 if include_c0 else n_ceps
    ceps = np.zeros(max_m, dtype=np.float64)
    for m in range(1, max_m + 1):
        val = alpha[m - 1] if m <= order else 0.0
        for k in range(1, m):
            if m - k <= order:
                val += (k / m) * ceps[k - 1] * alpha[m - k - 1]
        ceps[m - 1] = val

    c[start_idx:] = ceps
    return c


def extract_lpcc(
    waveform: np.ndarray,
    order: int = 16,
    win_length: int = 400,
    hop_length: int = 160,
    pre_emphasis: float = 0.97,
) -> np.ndarray:
    """Compute frame-aligned LPCC features of shape (101, order) in float32."""
    wav = np.asarray(waveform, dtype=np.float64)
    if pre_emphasis > 0.0 and len(wav) > 1:
        emphasized = np.empty_like(wav)
        emphasized[0] = wav[0]
        emphasized[1:] = wav[1:] - pre_emphasis * wav[:-1]
    else:
        emphasized = wav

    frames = _frame_signal_centered(
        emphasized, win_length=win_length, hop_length=hop_length
    )
    window = np.hamming(win_length)
    windowed = frames * window[None, :]

    out = np.zeros((len(windowed), order), dtype=np.float32)
    for idx, frame in enumerate(windowed):
        energy = float(np.sum(frame * frame))
        if energy < 1e-12:
            continue
        lpc_poly = librosa.lpc(frame, order=order)
        if not np.all(np.isfinite(lpc_poly)):
            continue
        ceps = _lpc_to_cepstrum(lpc_poly, n_ceps=order, include_c0=False)
        if np.all(np.isfinite(ceps)):
            out[idx] = ceps.astype(np.float32)
    return out


def _hz_to_bark(freq_hz: np.ndarray) -> np.ndarray:
    return 6.0 * np.arcsinh(freq_hz / 600.0)


def _bark_to_hz(bark: np.ndarray) -> np.ndarray:
    return 600.0 * np.sinh(bark / 6.0)


def _hermansky_bark_filterbank(
    sample_rate: int,
    n_fft: int,
    n_bands: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Hermansky (1990) Bark filterbank and equal-loudness curve."""
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    freqs_bark = _hz_to_bark(freqs_hz)

    max_bark = float(_hz_to_bark(np.array([sample_rate / 2.0]))[0])
    centers_bark = np.linspace(0.0, max_bark, n_bands)
    centers_hz = _bark_to_hz(centers_bark)

    fb = np.zeros((n_bands, len(freqs_hz)), dtype=np.float64)
    for i, b_c in enumerate(centers_bark):
        delta = freqs_bark - b_c
        band = np.zeros_like(delta)
        low_mask = (delta >= -2.5) & (delta <= -0.5)
        mid_mask = (delta > -0.5) & (delta < 0.5)
        high_mask = (delta >= 0.5) & (delta <= 1.3)
        band[low_mask] = 10.0 ** (1.0 * (delta[low_mask] + 0.5))
        band[mid_mask] = 1.0
        band[high_mask] = 10.0 ** (-2.5 * (delta[high_mask] - 0.5))
        fb[i] = band

    # Equal-loudness pre-emphasis curve (Hermansky 1990, eq. 5)
    w = 2.0 * np.pi * centers_hz
    w2 = w * w
    num = (w2 + 56.8e6) * (w2 * w2)
    den = ((w2 + 6.3e6) ** 2) * (w2 + 0.38e9) * ((w2**3) + 9.58e26)
    eql = num / np.maximum(den, 1e-30)
    # Clamp DC band cleanly to avoid exact zero multiplication
    if np.max(eql) > 0:
        eql = eql / np.max(eql)
    eql[0] = eql[1] * 0.5
    return fb, eql


def extract_plp(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    order: int = 12,
    n_ceps: int = 13,
    n_bands: int = 21,
) -> np.ndarray:
    """Compute Hermansky (1990) PLP features of shape (101, 13)."""
    if n_ceps < 1:
        raise ValueError("n_ceps must be >= 1")
    frames = _frame_signal_centered(
        waveform, win_length=win_length, hop_length=hop_length
    )
    window = np.hamming(win_length)
    windowed = frames * window[None, :]

    power_spec = np.abs(np.fft.rfft(windowed, n=n_fft, axis=-1)) ** 2
    fb, eql = _hermansky_bark_filterbank(
        sample_rate=sample_rate, n_fft=n_fft, n_bands=n_bands
    )

    # Critical-band integration -> equal-loudness -> cube-root compression
    bark_energy = power_spec @ fb.T  # (T, n_bands)
    weighted = bark_energy * eql[None, :]
    compressed = np.power(np.maximum(weighted, 1e-12), 0.33)

    # Mirror spectrum evenly around DC/Nyquist for autocorrelation via IDFT
    sym_spec = np.concatenate([compressed, compressed[:, -2:0:-1]], axis=1)
    autocorr = np.fft.ifft(sym_spec, axis=1).real[:, : order + 1]

    out = np.zeros((len(frames), n_ceps), dtype=np.float32)
    for idx, r in enumerate(autocorr):
        if r[0] <= 1e-12 or not np.all(np.isfinite(r)):
            continue
        r_toeplitz = r[:order].copy()
        r_toeplitz[0] += 1e-7 * r[0]
        try:
            a_coeffs = solve_toeplitz(
                (r_toeplitz, r_toeplitz), -r[1 : order + 1]
            )
        except np.linalg.LinAlgError:
            continue
        lpc_poly = np.concatenate([[1.0], a_coeffs])
        gain_var = max(float(r[0] + np.dot(a_coeffs, r[1 : order + 1])), 1e-12)
        ceps = _lpc_to_cepstrum(
            lpc_poly, n_ceps=n_ceps, include_c0=True, gain_var=gain_var
        )
        if np.all(np.isfinite(ceps)):
            out[idx] = ceps.astype(np.float32)
    return out
