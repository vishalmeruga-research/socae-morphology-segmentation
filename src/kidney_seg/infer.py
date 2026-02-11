from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from kidney_seg.data.transforms import resize_to, window_and_normalize
from kidney_seg.models.modeling import ModelConfig, SOCAEConfig, SegmentationModel
from kidney_seg.utils.config import load_yaml


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="Optional YAML config to rebuild model architecture.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    # If config provided, reconstruct exact model params
    if args.config:
        cfg = load_yaml(args.config)
        mcfg = ModelConfig(**cfg["model"])
        scfg = SOCAEConfig(**cfg.get("socae", {}))
    else:
        # Safe defaults if user didn't pass config
        mcfg = ModelConfig(backbone="unet2d", in_channels=1, num_classes=3, base_channels=32, res_depths=None)
        scfg = SOCAEConfig(enabled=False, latent_dim=128)

    model = SegmentationModel(mcfg, scfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    img_nii = nib.load(args.image)
    vol = img_nii.get_fdata(dtype=np.float32)  # HU-like
    aff = img_nii.affine

    # Simple axial inference slice-by-slice (axis=2). You can generalize.
    preds = []
    for s in range(vol.shape[2]):
        sl = vol[:, :, s]
        sl = window_and_normalize(sl, (-200, 400))
        sl = resize_to(sl, (512, 512), is_mask=False)
        x = torch.from_numpy(sl[None, None, ...]).to(device)
        logits = model(x)["logits"]
        pred = torch.softmax(logits, dim=1).argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
        preds.append(pred)

    pred_vol = np.stack(preds, axis=2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(pred_vol, aff), str(out_path))
    print(f"Saved prediction to {out_path}")


if __name__ == "__main__":
    main()
