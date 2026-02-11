from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from rich.console import Console
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from kidney_seg.data.kits import DataConfig, KiTS19SliceDataset
from kidney_seg.data.transforms import AugmentConfig
from kidney_seg.losses import LossConfig, hybrid_seg_loss, socae_shape_loss
from kidney_seg.metrics import compute_metrics_from_logits
from kidney_seg.models.modeling import ModelConfig, SOCAEConfig, SegmentationModel
from kidney_seg.utils.config import load_yaml, save_yaml
from kidney_seg.utils.repro import ReproConfig, seed_everything


console = Console()


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    dev = cfg.get("device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        console.print("[yellow]CUDA not available, falling back to CPU.[/yellow]")
        return torch.device("cpu")
    return torch.device(dev)


def _make_run_dir(out_dir: str, name: str) -> Path:
    root = Path(out_dir) / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "samples").mkdir(exist_ok=True)
    return root


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best: float) -> None:
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "best_metric": best},
        str(path),
    )


@torch.no_grad()
def validate(
    model: SegmentationModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    agg = {"dice": 0.0, "boundary": 0.0, "shape_conf": 0.0}
    n = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        out = model(x)
        m = compute_metrics_from_logits(out["logits"], y)
        for k in agg:
            agg[k] += m[k]
        n += 1
    return {k: v / max(1, n) for k, v in agg.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to a YAML config.")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    # Repro
    repro = ReproConfig(seed=int(cfg.get("seed", 42)), deterministic=bool(cfg.get("deterministic", False)))
    seed_everything(repro)

    device = _device_from_cfg(cfg)

    run_cfg = cfg["run"]
    run_dir = _make_run_dir(run_cfg["out_dir"], run_cfg["name"])
    save_yaml(run_dir / "config.snapshot.yaml", cfg)

    # Data
    dcfg = DataConfig(**cfg["data"])
    acfg = AugmentConfig(**cfg.get("augment", {}))

    ds_train = KiTS19SliceDataset(dcfg, split="train", augment=True, aug_cfg=acfg)
    ds_val = KiTS19SliceDataset(dcfg, split="val", augment=False, aug_cfg=acfg)

    train_loader = DataLoader(
        ds_train, batch_size=cfg["data"]["batch_size"], shuffle=True, num_workers=cfg["data"]["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        ds_val, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True
    )

    # Model
    mcfg = ModelConfig(**cfg["model"])
    scfg = SOCAEConfig(**cfg.get("socae", {}))
    model = SegmentationModel(mcfg, scfg).to(device)

    # Optimizer & scheduler
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, verbose=True)

    seg_loss_cfg = LossConfig(**cfg["loss"])
    shape_w = float(cfg.get("socae", {}).get("shape_loss_weight", 0.0))
    use_amp = bool(cfg["train"].get("amp", True))
    scaler = GradScaler(enabled=use_amp)

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    best_dice = -1.0
    patience = int(cfg["train"].get("early_stop_patience", 10))
    bad_epochs = 0

    metrics_path = run_dir / "metrics.jsonl"

    epochs = int(cfg["train"]["epochs"])
    log_every = int(cfg["train"]["log_every"])

    console.print(f"[bold]Run[/bold]: {run_cfg['name']}  | device={device}")

    for epoch in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}")

        for step, batch in enumerate(pbar, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                out = model(x)
                logits = out["logits"]

                loss_seg = hybrid_seg_loss(logits, y, seg_loss_cfg)

                # shape loss uses predicted hard mask (argmax); you can switch to soft masks if desired
                pred_mask = torch.softmax(logits, dim=1).argmax(dim=1)
                loss_shape = torch.tensor(0.0, device=device)
                if scfg.enabled and shape_w > 0.0:
                    loss_shape = socae_shape_loss(out["socae"], pred_mask, y, weight=shape_w)

                loss = loss_seg + loss_shape

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if step % log_every == 0:
                with torch.no_grad():
                    m = compute_metrics_from_logits(logits, y)
                pbar.set_postfix(
                    loss=float(loss.item()),
                    dice=f"{m['dice']:.3f}",
                    shape=f"{m['shape_conf']:.3f}",
                    bnd=f"{m['boundary']:.3f}",
                )
                global_step = (epoch - 1) * len(train_loader) + step
                writer.add_scalar("train/loss", float(loss.item()), global_step)
                writer.add_scalar("train/loss_seg", float(loss_seg.item()), global_step)
                writer.add_scalar("train/loss_shape", float(loss_shape.item()), global_step)
                writer.add_scalar("train/dice", m["dice"], global_step)
                writer.add_scalar("train/shape_conf", m["shape_conf"], global_step)
                writer.add_scalar("train/boundary", m["boundary"], global_step)

        # Validate
        val_m = validate(model, val_loader, device=device)
        writer.add_scalar("val/dice", val_m["dice"], epoch)
        writer.add_scalar("val/shape_conf", val_m["shape_conf"], epoch)
        writer.add_scalar("val/boundary", val_m["boundary"], epoch)

        # Scheduler monitors Dice (as in the paper)
        scheduler.step(val_m["dice"])

        # Log to jsonl
        rec = {"epoch": epoch, **val_m, "lr": opt.param_groups[0]["lr"]}
        metrics_path.write_text("", encoding="utf-8") if not metrics_path.exists() else None
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "
")

        console.print(f"epoch {epoch}: val dice={val_m['dice']:.4f} shape={val_m['shape_conf']:.4f} boundary={val_m['boundary']:.4f}")

        # Checkpointing
        ckpt = run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
        save_checkpoint(ckpt, model, opt, epoch, best_dice)

        if val_m["dice"] > best_dice:
            best_dice = val_m["dice"]
            bad_epochs = 0
            save_checkpoint(run_dir / "checkpoints" / "best.pt", model, opt, epoch, best_dice)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                console.print(f"[yellow]Early stopping (patience={patience}). Best dice={best_dice:.4f}[/yellow]")
                break

    writer.close()
    console.print(f"[green]Done.[/green] Best Dice={best_dice:.4f}. Outputs in {run_dir}")


if __name__ == "__main__":
    main()
