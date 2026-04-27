# Hybrid Sequence-Attention Weakly-Supervised Medical Image Segmentation

## 摘要

本次完整重跑完成資料準備、scribble weak-label、核心消融、pseudo-label 生成、半監督再訓練與 test 評估。實際下載的 Synapse/Multi-Atlas 標註只包含 `{0, 1}`，因此本報告嚴格定位為 binary medical image segmentation，不宣稱 classic Synapse 8-organ SOTA。

最佳弱/半監督模型為 `hybrid_pseudo`，test Dice 為 0.6752。Full-label U-Net upper bound 為 0.7269。

## 資料

- NIfTI files：238
- CT image volumes：155
- Segmentation volumes：83
- Complete image-label pairs：83
- Image-only volumes for pseudo-label：72
- Label values：`{0, 1}`
- Split：58 train / 12 validation / 13 test labeled volumes
- Pseudo split：130 train volumes

## 實驗結果

### unet_scribble

- Best validation Dice：0.1881 at epoch 50
- Test Dice：0.1602
- Params：0.1183M
- Checkpoint：`outputs\rerun_complete\unet_scribble\best.pt`

### hybrid_scribble

- Best validation Dice：0.6603 at epoch 50
- Test Dice：0.6159
- Params：0.4157M
- Checkpoint：`outputs\rerun_complete\hybrid_scribble\best.pt`

### mamba_heavy

- Best validation Dice：0.6180 at epoch 38
- Test Dice：0.5865
- Params：0.5105M
- Checkpoint：`outputs\rerun_complete\mamba_heavy\best.pt`

### attention_heavy

- Best validation Dice：0.3553 at epoch 50
- Test Dice：0.3508
- Params：0.4328M
- Checkpoint：`outputs\rerun_complete\attention_heavy\best.pt`

### unet_full_label

- Best validation Dice：0.8074 at epoch 48
- Test Dice：0.7269
- Params：0.1183M
- Checkpoint：`outputs\rerun_complete\unet_full_label\best.pt`

### hybrid_pseudo

- Best validation Dice：0.7232 at epoch 31
- Test Dice：0.6752
- Params：0.4157M
- Checkpoint：`outputs\rerun_complete\hybrid_pseudo\best.pt`

## 分析

Hybrid scribble 將 test Dice 從 U-Net scribble 的 0.1602 提升到 0.6159，顯示在 sparse scribble supervision 下，sequence-attention encoder 明顯優於單純 CNN baseline。

Hybrid scribble 也優於 Mamba-heavy (0.5865) 與 Attention-heavy (0.3508)，支持混合架構比單一路徑更穩定。

Pseudo-label 迭代進一步將 Hybrid test Dice 從 0.6159 提升到 0.6752，與 full-label U-Net 的差距縮小到 0.0517 Dice。

## 重要限制

- 目前資料是 binary mask，不是 Synapse 8-organ benchmark。
- 目前 Windows / Python 環境未安裝 `mamba-ssm`，sequence blocks 使用 gated sequence mixer fallback；若要宣稱 true Mamba SSM，需要在相容 CUDA/Linux 環境安裝 `mamba-ssm` 後重跑。
- 尚未加入 HD95、GFLOPs、throughput 與可視化圖。

## 可用 Claim

> We propose a compact hybrid sequence-attention segmentation framework for binary weakly-supervised medical image segmentation. On the downloaded Synapse/Multi-Atlas binary split, the hybrid model substantially improves scribble-supervised Dice over U-Net, and confidence-filtered pseudo-label refinement further narrows the gap to full-label supervision.

## 結論

本次完整重跑確認 Hybrid Sequence-Attention + pseudo-label refinement 是目前最好的弱/半監督設定。雖然資料限制使本專題不能宣稱 multi-organ SOTA，但已完成一個可重現、可消融、可報告的期末研究版本。
