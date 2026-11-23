"""Fixed 4-layer Conformer classifier wrapper and layer activation hook tap."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torchaudio

from speech_kws.models.frontends import SincNetFrontend


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for (B, T, D) acoustic frames."""

    def __init__(self, d_model: int = 80, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add fixed sinusoidal positional encodings to input frames."""
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :].to(dtype=x.dtype)


class ConformerKWS(nn.Module):
    """Shared 4-layer Conformer KWS classifier parameterized by front-end."""

    def __init__(
        self,
        frontend: nn.Module,
        num_classes: int = 35,
        input_dim: int = 80,
        num_heads: int = 4,
        ffn_dim: int = 128,
        num_layers: int = 4,
        depthwise_conv_kernel_size: int = 31,
        dropout: float = 0.1,
        use_group_norm: bool = True,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if pooling != "mean":
            raise ValueError(
                f"Unsupported pooling {pooling!r}; only 'mean' is supported."
            )
        self.frontend = frontend
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.pooling = pooling

        self.input_norm = nn.LayerNorm(input_dim)
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model=input_dim, max_len=512
        )
        self.conformer = torchaudio.models.Conformer(
            input_dim=input_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
            use_group_norm=use_group_norm,
        )
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward_features(
        self,
        waveforms: torch.Tensor,
        spec_augment: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run front-end, LayerNorm, positional encoding, and Conformer."""
        feats = self.frontend(waveforms)  # (B, T, D)
        if spec_augment is not None and self.training:
            feats = spec_augment(feats)

        x = self.input_norm(feats)
        x = self.pos_enc(x)
        lengths = torch.full(
            (x.size(0),),
            x.size(1),
            dtype=torch.long,
            device=x.device,
        )
        encoded, out_lengths = self.conformer(x, lengths)
        return encoded, out_lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        spec_augment: nn.Module | None = None,
    ) -> torch.Tensor:
        """Forward pass from raw waveforms (B, L) to logits (B, num_classes)."""
        encoded, _ = self.forward_features(waveforms, spec_augment=spec_augment)
        pooled = encoded.mean(dim=1)
        return self.classifier(pooled)

    def backbone_parameter_count(self) -> int:
        """Count all trainable parameters outside the acoustic front-end."""
        frontend_ids = {id(p) for p in self.frontend.parameters()}
        return sum(
            p.numel() for p in self.parameters() if id(p) not in frontend_ids
        )

    def frontend_parameter_count(self) -> int:
        """Count trainable parameters inside the acoustic front-end."""
        return sum(
            p.numel() for p in self.frontend.parameters() if p.requires_grad
        )

    def parameter_groups(
        self, weight_decay: float = 1e-2
    ) -> list[dict[str, Any]]:
        """Put SincNet cutoffs in a zero-weight-decay optimizer group."""
        cutoff_params: list[nn.Parameter] = []
        if isinstance(self.frontend, SincNetFrontend):
            cutoff_params = self.frontend.cutoff_parameters()

        cutoff_ids = {id(p) for p in cutoff_params}
        decay_params = [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in cutoff_ids
        ]

        groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": weight_decay}
        ]
        if cutoff_params:
            groups.append({"params": cutoff_params, "weight_decay": 0.0})
        return groups


class ConformerActivationTap:
    """Capture post-MHSA and post-Conv activations from all Conformer layers."""

    def __init__(self, model: ConformerKWS, detach_to_cpu: bool = True) -> None:
        self.model = model
        self.detach_to_cpu = detach_to_cpu
        self.activations: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, key: str, transpose_tb: bool):
        def hook(
            _module: nn.Module, _inputs: tuple[Any, ...], output: Any
        ) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            if transpose_tb:
                # torchaudio ConformerLayer runs self_attn in (T, B, D) layout
                tensor = tensor.transpose(0, 1)
            if self.detach_to_cpu:
                tensor = tensor.detach().cpu()
            self.activations[key] = tensor.contiguous()

        return hook

    def __enter__(self) -> ConformerActivationTap:
        self.activations.clear()
        for idx, layer in enumerate(self.model.conformer.conformer_layers):
            h_mhsa = layer.self_attn.register_forward_hook(
                self._make_hook(f"layer_{idx}_mhsa", transpose_tb=True)
            )
            # conv_module already operates in (B, T, D)
            h_conv = layer.conv_module.register_forward_hook(
                self._make_hook(f"layer_{idx}_conv", transpose_tb=False)
            )
            self._handles.extend([h_mhsa, h_conv])
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
