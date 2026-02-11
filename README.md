# Kidney Segmentation with SOCAE Shape Priors (KiTS19)

Production-ready starter repo to reproduce and extend the paper:
**"Evaluating SOCAE-Driven Morphological Precision in Kidney Segmentation with a Deep ResNet269 Framework"**.  
(Uses KiTS19 CT scans; compares a U-Net baseline vs a deeper residual backbone + SOCAE shape-prior loss.)  

> Paper context: windowing [-200, 400] HU, resampling to 1mm³, 512×512 slices, augmentations (flip/contrast/gamma),
> and a hybrid loss with Dice + BCE plus shape consistency penalty. See the paper PDF for details.

## What’s included

- Clean, modular PyTorch code (`src/`)
- Dataset pipeline for KiTS19-style NIfTI volumes (kidney + tumor labels)
- Two segmentation backbones:
  - **UNet2D**
  - **ResUNet2D** (a “deep residual” option; practical stand-in for ResNet269-style depth)
- **SOCAE module** trained jointly as an auxiliary head to enforce shape priors
- Training / validation loop with:
  - Dice + BCE segmentation loss
  - Shape loss (distance-map reconstruction) with configurable weight
  - Metrics: Dice, boundary score, shape confidence (implemented + documented)
- Reproducible experiment configuration via YAML
- CLI entrypoints

## Quickstart

### 1) Create env & install deps

```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
pip install -e .
```

### 2) Prepare dataset

This repo expects a **KiTS19-like** folder:

```
data/kits19/
  imagesTr/
    case_00000.nii.gz
    ...
  labelsTr/
    case_00000.nii.gz
    ...
```

If your dataset naming differs, update `src/kidney_seg/data/kits.py`.

### 3) Run training

```bash
python -m kidney_seg.train --config configs/unet_socae.yaml
python -m kidney_seg.train --config configs/resunet_socae.yaml
```

Artifacts are saved to `runs/<run_name>/`:
- checkpoints
- metrics.jsonl
- TensorBoard logs
- sample predictions

### 4) Inference on a volume

```bash
python -m kidney_seg.infer   --ckpt runs/<run_name>/checkpoints/best.pt   --image data/kits19/imagesTr/case_00000.nii.gz   --out outputs/case_00000_pred.nii.gz
```

## Notes on “ResNet269+SOCAE”

The paper references **ResNet269** depth/feature hierarchy. This starter repo provides a practical, reproducible
**ResUNet2D** with configurable residual depth. You can scale the `res_depths` in config to approximate “very deep”
behavior while keeping code maintainable.

If you *must* replicate a specific published ResNet269d block layout, add it in `src/kidney_seg/models/backbones.py`
and plug into `SegmentationModel`.

## Reproducibility checklist

- Set seeds (`config.seed`)
- Use deterministic CuDNN (optional; slower) (`config.deterministic`)
- Log: git commit hash, environment, config snapshot (done automatically)

## Citation

If you use this repo in academic work, cite the original paper.

## License

MIT (you can change if needed).
