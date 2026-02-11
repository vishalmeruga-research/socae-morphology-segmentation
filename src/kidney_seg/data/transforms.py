from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import cv2


@dataclass(frozen=True)
class AugmentConfig:
    hflip_p: float = 0.5
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    gamma_range: Tuple[float, float] = (0.8, 1.2)


def window_and_normalize(img_hu: np.ndarray, window: Tuple[int, int]) -> np.ndarray:
    """Apply HU windowing and map intensities to [0, 1]."""
    lo, hi = window
    img = np.clip(img_hu, lo, hi)
    img = (img - lo) / float(hi - lo)
    return img.astype(np.float32)


def resize_to(img: np.ndarray, size_hw: Tuple[int, int], is_mask: bool) -> np.ndarray:
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    out = cv2.resize(img, (size_hw[1], size_hw[0]), interpolation=interp)
    return out


def random_hflip(img: np.ndarray, mask: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    if np.random.rand() < p:
        img = np.flip(img, axis=1).copy()
        mask = np.flip(mask, axis=1).copy()
    return img, mask


def random_contrast(img: np.ndarray, contrast_range: Tuple[float, float]) -> np.ndarray:
    c = np.random.uniform(*contrast_range)
    mean = img.mean()
    out = (img - mean) * c + mean
    return np.clip(out, 0.0, 1.0)


def random_gamma(img: np.ndarray, gamma_range: Tuple[float, float]) -> np.ndarray:
    g = np.random.uniform(*gamma_range)
    out = np.power(np.clip(img, 0.0, 1.0), g)
    return out.astype(np.float32)


def apply_train_augment(img: np.ndarray, mask: np.ndarray, cfg: AugmentConfig) -> tuple[np.ndarray, np.ndarray]:
    img, mask = random_hflip(img, mask, cfg.hflip_p)
    img = random_contrast(img, cfg.contrast_range)
    img = random_gamma(img, cfg.gamma_range)
    return img, mask
