from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ReproConfig:
    seed: int = 42
    deterministic: bool = False


def seed_everything(cfg: ReproConfig) -> None:
    """Seed python, numpy, torch for reproducibility.

    Deterministic mode reduces non-determinism but can slow down training.
    """
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    os.environ["PYTHONHASHSEED"] = str(cfg.seed)

    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
