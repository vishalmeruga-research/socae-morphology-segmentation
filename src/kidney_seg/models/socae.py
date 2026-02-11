from __future__ import annotations

import torch
import torch.nn as nn


class SOCAE(nn.Module):
    """Shape-Oriented Convolutional Auto-Encoder (SOCAE) module.

    Practical interpretation:
    - Input: a binary (or multi-class) mask-derived distance map (ground truth) OR
             optionally a *predicted* soft mask-derived distance map (model output).
    - Objective: reconstruct the distance map through a bottleneck (latent), forcing a compact
                 representation of plausible shapes. This creates a **shape prior**.

    Integration strategy used here:
    - During training, compute distance maps from the GT mask and predicted mask.
    - Minimize reconstruction error for both (or just predicted), plus consistency.
    - The segmentation model is encouraged to produce masks that align with the learned
      low-dimensional shape manifold.

    This matches the paper's intent: "incorporate shape priors" and improve boundary/shape consistency.
    """

    def __init__(self, in_ch: int = 1, latent_dim: int = 128, base_ch: int = 16) -> None:
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.to_latent = nn.Sequential(
            nn.Conv2d(base_ch * 4, latent_dim, 1),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.dec = nn.Sequential(
            nn.Conv2d(latent_dim, base_ch * 4, 1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> dict:
        """Return reconstruction and latent feature map."""
        h = self.enc(x)
        z = self.to_latent(h)
        recon = self.dec(z)
        return {"recon": recon, "latent": z}
