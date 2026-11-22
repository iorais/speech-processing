# Interpretable Speech Front-Ends in a Fixed Conformer

Controlled evaluation of whether learnable raw-waveform bandpass filters (**SincNet**) outperform fixed classical auditory DSP (**Log-Mel**) on **Google Speech Commands v2** (35-class primary benchmark + 12-class clean anchor) when the downstream neural classifier (**4-layer Conformer**, ~364k params) is held strictly constant—bracketed by classical **MFCC + GMM-HMM** and pretrained **Whisper-tiny**.

## Living Project Guide

The interactive project plan, speech DSP visualizers, experimental specs, demo runbook, and execution checklist live in:

- [`docs/index.html`](docs/index.html) — open directly in a browser (or publish via GitHub Pages from `/docs`).

## Four-Architecture Lineup

| # | Model | Acoustic Front-End | Downstream Classifier | Role |
|---|---|---|---|---|
| 1 | **MFCC + GMM-HMM** | 39-dim MFCC (static + Δ + ΔΔ) + CMVN | 35 left-to-right word HMMs (+ silence HMM) | Classical generative baseline on CPU |
| 2 | **Mel-Conformer** | Fixed 80-bin Log-Mel (25 ms / 10 ms hop) | 4-layer `torchaudio.models.Conformer` (*d*=80, ~364k) | Primary fixed-DSP neural benchmark |
| 3 | **SincNet-Conformer** | 80 learnable sinc bandpass filters (*K*=401, 160 cutoffs) | *Identical* 4-layer Conformer (~364k) | Isolates learnable bandpass filtering (+ Linear-init ablation) |
| 4 | **Whisper-tiny** | 80-bin Log-Mel (30 s padded) | Zero-shot transcript match + frozen encoder linear head (first 50 frames) | Foundation ASR cascade vs. direct Speech-to-Class |

## Evaluation Pillars

1. **Accuracy & Noise Robustness:** Clean test accuracy, SNR sweeps from 20 dB down to −5 dB on held-out GSC and unseen external noise (DEMAND/MUSAN), and minimal-pair confusion (`"tree"` vs. `"three"`).
2. **Interpretability & Probing:** Jensen-Shannon Distance (JSD) filterbank drift analysis and layer-wise post-Conv vs. post-MHSA probing against MFCC, PLP, LPCC (regularized CCA/PWCCA), Word ID, and Speaker ID (linear probes with control-task selectivity).
3. **Real-Time On-Device Demo:** Concurrent 4-model inference on Apple Silicon (M5 Max) with live Mel vs. SincNet activation heatmaps, Replay + SNR noise mixer fallback, and Voice-Controlled Snake mode.
