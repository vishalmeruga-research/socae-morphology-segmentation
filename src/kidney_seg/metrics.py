from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


def one_hot(mask: torch.Tensor, num_classes: int) -> torch.Tensor:
    # mask: (B,H,W) int64
    return F.one_hot(mask.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()


def dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Dice over foreground (kidney + tumor) combined."""
    # pred/target: (B,H,W) int
    pred_fg = (pred > 0).float()
    tgt_fg = (target > 0).float()
    inter = (pred_fg * tgt_fg).sum().item()
    den = pred_fg.sum().item() + tgt_fg.sum().item()
    return (2.0 * inter + eps) / (den + eps)


def signed_distance_map(binary: np.ndarray) -> np.ndarray:
    """Signed distance map: positive inside, negative outside."""
    binary = binary.astype(bool)
    if binary.sum() == 0:
        return np.zeros_like(binary, dtype=np.float32)

    dist_in = ndi.distance_transform_edt(binary)
    dist_out = ndi.distance_transform_edt(~binary)
    sdm = dist_in - dist_out
    # normalize for stability
    sdm = sdm / (np.max(np.abs(sdm)) + 1e-6)
    return sdm.astype(np.float32)


def boundary_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Boundary score in [0,1] based on symmetric average surface distance (normalized).

    This is a practical metric aligned with the paper's "boundary preservation" emphasis.
    Higher is better.
    """
    pred_b = find_boundaries(pred, mode="outer")
    gt_b = find_boundaries(gt, mode="outer")

    if pred_b.sum() == 0 and gt_b.sum() == 0:
        return 1.0
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0

    # distance from each boundary pixel to the other boundary set
    dt_gt = ndi.distance_transform_edt(~gt_b)
    dt_pred = ndi.distance_transform_edt(~pred_b)

    d1 = dt_gt[pred_b].mean()
    d2 = dt_pred[gt_b].mean()
    asd = 0.5 * (d1 + d2)

    # normalize (heuristic): 20 pixels typical kidney boundary tolerance at 512x512
    score = float(np.exp(-asd / 20.0))
    return max(0.0, min(1.0, score))


def shape_confidence(pred: np.ndarray, gt: np.ndarray) -> float:
    """Shape confidence in [0,1] using distance-map agreement.

    Implementation idea:
    - Compute signed distance maps for predicted and GT kidney foreground.
    - Score = 1 - mean absolute error over a band around the boundary.

    This aligns with the paper's concept of assessing "shape retention" via a shape descriptor.
    """
    pred_fg = (pred > 0).astype(np.uint8)
    gt_fg = (gt > 0).astype(np.uint8)

    sdm_p = signed_distance_map(pred_fg)
    sdm_g = signed_distance_map(gt_fg)

    # boundary band: |sdm| < 0.3 is near-boundary
    band = (np.abs(sdm_g) < 0.3)
    if band.sum() == 0:
        band = np.ones_like(band, dtype=bool)

    mae = np.mean(np.abs(sdm_p[band] - sdm_g[band]))
    score = float(max(0.0, 1.0 - mae))
    return max(0.0, min(1.0, score))


def compute_metrics_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """Compute batch metrics from model logits and GT mask."""
    probs = softmax_probs(logits)
    pred = probs.argmax(dim=1)  # (B,H,W)

    # compute on CPU numpy per-sample (cheap for 2D slices)
    dice_list, b_list, s_list = [], [], []
    pred_np = pred.detach().cpu().numpy()
    gt_np = mask.detach().cpu().numpy()
    for p, g in zip(pred_np, gt_np):
        dice_list.append(dice_score(torch.from_numpy(p), torch.from_numpy(g)))
        b_list.append(boundary_score(p, g))
        s_list.append(shape_confidence(p, g))

    return {
        "dice": float(np.mean(dice_list)),
        "boundary": float(np.mean(b_list)),
        "shape_conf": float(np.mean(s_list)),
    }
