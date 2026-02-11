from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from kidney_seg.data.transforms import (
    AugmentConfig,
    apply_train_augment,
    resize_to,
    window_and_normalize,
)


@dataclass(frozen=True)
class DataConfig:
    root: str
    slice_axis: int = 2
    target_size: Tuple[int, int] = (512, 512)
    window: Tuple[int, int] = (-200, 400)
    train_split: float = 0.85


def _list_cases(root: Path) -> List[str]:
    images = sorted((root / "imagesTr").glob("*.nii*"))
    # case ids are filename stem without .nii(.gz)
    return [p.name.replace(".nii.gz", "").replace(".nii", "") for p in images]


def _load_nii(path: Path) -> np.ndarray:
    arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    return arr


class KiTS19SliceDataset(Dataset):
    """2D slice dataset for KiTS-style volumes.

    Labels are expected as:
      0=background, 1=kidney, 2=tumor
    This matches common KiTS19 conventions.

    We train slice-wise because the paper describes 512×512 slices and 2D-style augmentations.
    """

    def __init__(
        self,
        cfg: DataConfig,
        split: str,
        augment: bool,
        aug_cfg: AugmentConfig,
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.augment = augment
        self.aug_cfg = aug_cfg

        case_ids = _list_cases(self.root)
        if len(case_ids) == 0:
            raise FileNotFoundError(
                f"No cases found under {self.root}. Expected data/kits19/imagesTr/*.nii.gz"
            )

        # deterministic split by sorting
        n_train = int(len(case_ids) * cfg.train_split)
        self.case_ids = case_ids[:n_train] if split == "train" else case_ids[n_train:]

        # build slice index: list of (case_id, slice_idx)
        self.index: List[Tuple[str, int]] = []
        for cid in self.case_ids:
            img_path = self.root / "imagesTr" / f"{cid}.nii.gz"
            vol = _load_nii(img_path)
            n_slices = vol.shape[cfg.slice_axis]
            for s in range(n_slices):
                self.index.append((cid, s))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        cid, s = self.index[i]
        img_path = self.root / "imagesTr" / f"{cid}.nii.gz"
        lbl_path = self.root / "labelsTr" / f"{cid}.nii.gz"

        vol = _load_nii(img_path)        # HU-like values
        lbl = _load_nii(lbl_path).astype(np.int64)

        # extract slice along chosen axis
        if self.cfg.slice_axis == 0:
            img = vol[s, :, :]
            mask = lbl[s, :, :]
        elif self.cfg.slice_axis == 1:
            img = vol[:, s, :]
            mask = lbl[:, s, :]
        else:
            img = vol[:, :, s]
            mask = lbl[:, :, s]

        img = window_and_normalize(img, self.cfg.window)
        img = resize_to(img, self.cfg.target_size, is_mask=False)
        mask = resize_to(mask, self.cfg.target_size, is_mask=True).astype(np.int64)

        if self.augment:
            img, mask = apply_train_augment(img, mask, self.aug_cfg)

        # torch tensors
        img_t = torch.from_numpy(img[None, ...])  # (1,H,W)
        mask_t = torch.from_numpy(mask)           # (H,W)

        return {"image": img_t, "mask": mask_t, "case_id": cid, "slice_idx": s}
