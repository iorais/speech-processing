"""SpecAugment 2D time/frequency masking for (B, T, D) acoustic features."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchaudio


class SpecAugment2D(nn.Module):
    """Apply time and frequency masking to ``(B, T, D)`` feature tensors.

    Wraps ``torchaudio.transforms.TimeMasking`` and
    ``torchaudio.transforms.FrequencyMasking`` with ``iid_masks=True`` by
    default so each sample in a batch receives independent masks on the tensor's
    active device (avoiding CPU-GPU syncs on MPS). Active only during
    ``self.training``.
    """

    def __init__(
        self,
        time_mask_param: int = 20,
        num_time_masks: int = 2,
        freq_mask_param: int = 12,
        num_freq_masks: int = 2,
        iid_masks: bool = True,
        mask_value: float = 0.0,
    ) -> None:
        super().__init__()
        if time_mask_param < 0 or num_time_masks < 0:
            raise ValueError(
                "time_mask_param and num_time_masks must be non-negative."
            )
        if freq_mask_param < 0 or num_freq_masks < 0:
            raise ValueError(
                "freq_mask_param and num_freq_masks must be non-negative."
            )

        self.time_mask_param = int(time_mask_param)
        self.num_time_masks = int(num_time_masks)
        self.freq_mask_param = int(freq_mask_param)
        self.num_freq_masks = int(num_freq_masks)
        self.iid_masks = bool(iid_masks)
        self.mask_value = float(mask_value)

        self.time_mask = torchaudio.transforms.TimeMasking(
            time_mask_param=self.time_mask_param,
            iid_masks=self.iid_masks,
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=self.freq_mask_param,
            iid_masks=self.iid_masks,
        )

    def _apply_axis_mask(
        self,
        spec: torch.Tensor,
        transform: nn.Module,
        mask_param: int,
        axis: int,
    ) -> torch.Tensor:
        axis_len = spec.size(axis)
        if axis_len <= 1:
            return spec
        if mask_param < axis_len:
            return transform(spec, mask_value=self.mask_value)
        eff_param = axis_len - 1
        if self.iid_masks:
            return torchaudio.functional.mask_along_axis_iid(
                spec,
                mask_param=eff_param,
                mask_value=self.mask_value,
                axis=axis,
            )
        return torchaudio.functional.mask_along_axis(
            spec,
            mask_param=eff_param,
            mask_value=self.mask_value,
            axis=axis,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mask ``(B, T, D)`` features during training and return ``(B, T, D)``.

        Args:
            x: Input acoustic feature tensor of shape ``(B, T, D)``.

        Returns:
            Masked contiguous tensor of shape ``(B, T, D)`` during training, or
            ``x`` unchanged during evaluation.

        Raises:
            ValueError: If ``x.ndim != 3``.
        """
        if not self.training:
            return x
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D (B, T, D) tensor, got shape {tuple(x.shape)}."
            )
        if x.size(0) == 0 or x.size(1) == 0 or x.size(2) == 0:
            return x

        # Zero-copy view from (B, T, D) to torchaudio's (B, D, T) layout.
        spec = x.transpose(1, 2)
        if self.time_mask_param > 0 and self.num_time_masks > 0:
            for _ in range(self.num_time_masks):
                spec = self._apply_axis_mask(
                    spec, self.time_mask, self.time_mask_param, axis=2
                )
        if self.freq_mask_param > 0 and self.num_freq_masks > 0:
            for _ in range(self.num_freq_masks):
                spec = self._apply_axis_mask(
                    spec, self.freq_mask, self.freq_mask_param, axis=1
                )
        return spec.transpose(1, 2).contiguous()


def build_spec_augment_from_config(
    cfg: dict[str, Any],
) -> SpecAugment2D | None:
    """Instantiate ``SpecAugment2D`` from a resolved config dictionary.

    Args:
        cfg: Resolved YAML configuration dictionary.

    Returns:
        Configured ``SpecAugment2D`` instance if enabled, else ``None``.
    """
    spec_cfg = cfg.get("spec_augment")
    if not spec_cfg or not bool(spec_cfg.get("enabled", True)):
        return None
    return SpecAugment2D(
        time_mask_param=int(spec_cfg.get("time_mask_param", 20)),
        num_time_masks=int(spec_cfg.get("num_time_masks", 2)),
        freq_mask_param=int(spec_cfg.get("freq_mask_param", 12)),
        num_freq_masks=int(spec_cfg.get("num_freq_masks", 2)),
        iid_masks=bool(spec_cfg.get("iid_masks", True)),
        mask_value=float(spec_cfg.get("mask_value", 0.0)),
    )
