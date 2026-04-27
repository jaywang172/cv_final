# Experiment Plan

## Dataset Reality Check

The downloaded Synapse files are valid NIfTI volumes, but their segmentation masks are binary:

- Label values: `{0, 1}`
- Complete pairs: 83
- Image-only volumes: 72

This supports a binary weakly supervised segmentation study. It does not yet support the classic Synapse 8-organ claim. For an 8-organ final report, replace or extend the dataset with the TransUNet/Swin-UNet preprocessed Synapse multi-organ labels.

## Immediate Experiments

1. U-Net with scribble labels
2. U-Net with full labels
3. Weak-HybridMamba with scribble labels
4. Mamba-heavy hybrid variant
5. Attention-heavy hybrid variant

## Metrics

- Primary: foreground Dice
- Secondary: validation loss
- Efficiency: train speed and parameter count

## First Defensible Claim

Weak-HybridMamba is evaluated as a compact sequence-attention encoder for binary weakly supervised medical segmentation. The first research claim should compare it against U-Net under the same scribble supervision and data split.

## Upgrade Path

After obtaining stable binary results:

1. Download the true multi-class Synapse 8-organ labels.
2. Set `model.num_classes` to the number of classes plus background.
3. Re-run `scripts/prepare_synapse.py --generate-scribbles`.
4. Repeat the ablation suite.
5. Add HD95 and per-organ Dice tables for the final report.
