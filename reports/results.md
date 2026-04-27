# Current Results

Dataset: downloaded Synapse/Multi-Atlas NIfTI files, binary labels only (`0/1`).

Runtime note: `mamba-ssm` is not installed on this Windows/Python environment, so the current sequence blocks used the built-in gated sequence mixer fallback. Install `mamba-ssm` on a compatible CUDA/Linux environment before claiming true Mamba SSM results.

Split:

- Train volumes: 58
- Validation volumes: 12
- Test volumes: 13
- Training slices per epoch: 153 batches at batch size 4
- Pseudo-augmented training split: 130 train volumes, 370 batches per epoch

Completed experiments:

- `unet_scribble`
  - Best validation Dice: 0.1906 at epoch 45
  - Test Dice: 0.1650
  - Params: 0.118M
  - Checkpoint: `outputs/synapse/best.pt`

- `hybrid_scribble`
  - Best validation Dice: 0.6576 at epoch 46
  - Test Dice: 0.6178
  - Params: 0.416M
  - Checkpoint: `outputs/ablations/hybrid_scribble/best.pt`

- `unet_full_label`
  - Best validation Dice: 0.8073 at epoch 48
  - Test Dice: 0.7228
  - Params: 0.118M
  - Checkpoint: `outputs/ablations/unet_full_label/best.pt`

- `mamba_heavy`
  - Best validation Dice: 0.6173 at epoch 48
  - Test Dice: 0.5920
  - Params: 0.510M
  - Checkpoint: `outputs/ablations/mamba_heavy/best.pt`

- `attention_heavy`
  - Best validation Dice: 0.3496 at epoch 50
  - Test Dice: 0.3457
  - Params: 0.433M
  - Checkpoint: `outputs/ablations/attention_heavy/best.pt`

- `hybrid_pseudo`
  - Best validation Dice: 0.7276 at epoch 18
  - Test Dice: 0.6810
  - Params: 0.416M
  - Checkpoint: `outputs/ablations/hybrid_pseudo/best.pt`

Interpretation:

- The current downloaded dataset supports a binary segmentation study, not the classic Synapse 8-organ benchmark.
- Under the same scribble supervision, `hybrid_scribble` strongly outperforms `unet_scribble` on this split.
- Full-label U-Net remains the upper bound among completed experiments, but `hybrid_pseudo` narrows the test Dice gap to about 0.042.
- `hybrid_scribble` also beats both `mamba_heavy` and `attention_heavy`, supporting the hybrid sequence-attention design claim on this binary split.
- `attention_heavy` performs poorly in this small-data weak-label setting, while Mamba-heavy remains competitive but below the hybrid model.
- Pseudo-label training improves Hybrid test Dice from 0.6178 to 0.6810, supporting iterative pseudo-label refinement as a useful weak/semi-supervised step.
