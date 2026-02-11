from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from kidney_seg.models.backbones import UNet2D, ResUNet2D
from kidney_seg.models.socae import SOCAE


@dataclass(frozen=True)
class ModelConfig:
    backbone: str
    in_channels: int
    num_classes: int
    base_channels: int = 32
    res_depths: List[int] | None = None


@dataclass(frozen=True)
class SOCAEConfig:
    enabled: bool = True
    latent_dim: int = 128


class SegmentationModel(nn.Module):
    """Backbone + segmentation head + optional SOCAE module."""

    def __init__(self, mcfg: ModelConfig, scfg: SOCAEConfig) -> None:
        super().__init__()

        if mcfg.backbone.lower() == "unet2d":
            self.backbone = UNet2D(mcfg.in_channels, base_ch=mcfg.base_channels)
        elif mcfg.backbone.lower() == "resunet2d":
            self.backbone = ResUNet2D(
                mcfg.in_channels, base_ch=mcfg.base_channels, res_depths=mcfg.res_depths
            )
        else:
            raise ValueError(f"Unknown backbone: {mcfg.backbone}")

        self.seg_head = nn.Conv2d(self.backbone.out_ch, mcfg.num_classes, kernel_size=1)

        self.socae_enabled = scfg.enabled
        self.socae = SOCAE(in_ch=1, latent_dim=scfg.latent_dim) if scfg.enabled else None

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        feat, feats = self.backbone(x)
        logits = self.seg_head(feat)
        out: Dict[str, Any] = {"logits": logits, "features": feats}

        # SOCAE is used by the trainer on distance maps; we expose module here for convenience.
        if self.socae_enabled and self.socae is not None:
            out["socae"] = self.socae
        return out
