# Weak-HybridMamba

Hybrid Mamba-Transformer weakly supervised medical image segmentation project for Synapse multi-organ CT.

## Current Dataset

The Synapse raw folder contains 238 NIfTI files:

- 155 CT image volumes: `*_avg.nii.gz`
- 83 segmentation volumes: `*_avg_seg.nii.gz`
- 83 complete image-label pairs for supervised or scribble-supervised training
- Current labels contain values `{0, 1}`, so this download is usable as a binary segmentation dataset. For the classic Synapse 8-organ benchmark, download the multi-class label release used by TransUNet/Swin-UNet papers.
- 72 image-only volumes reserved for pseudo-label / semi-supervised iterations

## Setup

```bash
pip install -r requirements.txt
```

`mamba-ssm` is optional for the first smoke test. If it is unavailable, the model uses a lightweight gated sequence mixer fallback. Install `mamba-ssm` later on a CUDA machine for the real Mamba experiments.

For a true Mamba run on Google Colab, use `COLAB_MAMBA.md` and `configs/synapse_colab_mamba.yaml`.

## Prepare Data

Download files from your Synapse Download List:

```powershell
python -m pip install -r requirements.txt
$env:SYNAPSE_AUTH_TOKEN="your_personal_access_token"
python scripts/download_synapse_list.py --output-dir data/raw
Remove-Item Env:SYNAPSE_AUTH_TOKEN
```

Do not paste the real token into source files or commit it.

Create deterministic train/val/test splits:

```bash
python scripts/prepare_synapse.py
```

Generate sparse scribble labels from full masks:

```bash
python scripts/prepare_synapse.py --generate-scribbles
```

Outputs:

```text
data/processed/synapse/manifest.json
data/processed/synapse/splits.json
data/weak_labels/synapse_scribble/
```

## Train

Fast baseline:

```bash
python -m weak_hybridmamba.train --config configs/synapse.yaml --model-name unet
```

Hybrid Mamba-ViT:

```bash
python -m weak_hybridmamba.train --config configs/synapse.yaml --model-name weak_hybridmamba
```

Checkpoints and history are written to:

```text
outputs/synapse/
```

## Evaluate

```bash
python -m weak_hybridmamba.evaluate --config configs/synapse.yaml --split test
```

## Pseudo Labels

After training a checkpoint:

```bash
python scripts/generate_pseudo_labels.py --checkpoint outputs/synapse/best.pt --confidence 0.7
```

This writes confidence-filtered labels for the 72 image-only volumes to `data/pseudo_labels/synapse/`.

## Initial Ablations

Use `configs/synapse.yaml` and override these fields for the first report:

- U-Net baseline: `--model-name unet`
- Hybrid model: `--model-name weak_hybridmamba`
- Mamba-heavy variant: set `model.mamba_layers: 6`, `model.attn_layers: 1`
- Attention-heavy variant: set `model.mamba_layers: 1`, `model.attn_layers: 4`
- Supervised vs scribble: set `data.weak_label: null` or `data.weak_label: scribble`

The first defensible claim should be: whether a compact Hybrid Mamba-ViT encoder improves scribble-supervised Synapse Dice over a CNN baseline under the same split and annotation budget.
