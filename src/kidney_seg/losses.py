from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from kidney_seg.metrics import signed_distance_map


@dataclass(frozen=True)
class LossConfig:
    bce_weight: float = 0.3
    dice_weight: float = 0.7


def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss over foreground (kidney + tumor)."""
    probs = torch.softmax(logits, dim=1)  # (B,C,H,W)
    # foreground probability = 1 - background
    fg = 1.0 - probs[:, 0:1, :, :]
    tgt_fg = (target > 0).float().unsqueeze(1)

    inter = (fg * tgt_fg).sum(dim=(2, 3))
    den = fg.sum(dim=(2, 3)) + tgt_fg.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


def bce_loss_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy on foreground vs background."""
    # Use background vs foreground binary
    fg_logits = torch.logsumexp(logits[:, 1:, :, :], dim=1, keepdim=True) - logits[:, 0:1, :, :]
    tgt = (target > 0).float().unsqueeze(1)
    return F.binary_cross_entropy_with_logits(fg_logits, tgt)


def hybrid_seg_loss(logits: torch.Tensor, target: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    return cfg.bce_weight * bce_loss_from_logits(logits, target) + cfg.dice_weight * dice_loss_from_logits(
        logits, target
    )


def batch_signed_distance_map(mask: torch.Tensor) -> torch.Tensor:
    """Compute signed distance maps for a batch of foreground masks.

    mask: (B,H,W) integer label mask
    returns: (B,1,H,W) float tensor
    """
    mask_np = (mask.detach().cpu().numpy() > 0).astype(np.uint8)
    sdm = np.stack([signed_distance_map(m) for m in mask_np], axis=0)  # (B,H,W)
    return torch.from_numpy(sdm[:, None, :, :]).to(mask.device)


def socae_shape_loss(
    socae_module,
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Shape prior loss using SOCAE reconstruction on distance maps.

    Strategy:
    - Compute signed distance maps for GT and predicted masks.
    - Pass them through SOCAE and penalize reconstruction error.
    - Also encourage predicted and GT latent spaces to be similar (optional, via recon alignment).

    This is a pragmatic implementation of 'shape consistency penalties' mentioned in the paper.
    """
    if weight <= 0:
        return torch.tensor(0.0, device=gt_mask.device)

    # (B,1,H,W)
    gt_sdm = batch_signed_distance_map(gt_mask)
    pred_sdm = batch_signed_distance_map(pred_mask)

    out_gt = socae_module(gt_sdm)
    out_pr = socae_module(pred_sdm)

    # Reconstruction losses
    l_gt = F.l1_loss(out_gt["recon"], gt_sdm)
    l_pr = F.l1_loss(out_pr["recon"], pred_sdm)

    # Encourage predicted shapes to lie near GT manifold (latent alignment)
    l_lat = F.mse_loss(out_pr["latent"], out_gt["latent"].detach())

    return weight * (l_gt + l_pr + 0.1 * l_lat)
