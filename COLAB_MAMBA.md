# Colab True Mamba Run

這份指南是在 Google Colab 上跑 **真正 `mamba-ssm`** 版本，不使用本機 fallback mixer。

## 1. Colab Runtime

請選：

```text
Runtime -> Change runtime type -> GPU
```

建議 GPU：

- T4 16GB：可跑 `image_size=128`, `batch_size=4`
- A100：可把 `image_size` 提高到 224 或增加 batch size

## 2. 上傳專案

最簡單方式是把整個資料夾壓成 zip，上傳到 Colab 後解壓：

```bash
unzip 期末CV.zip -d /content/
cd /content/期末CV
```

確認資料在：

```text
data/raw/*.nii.gz
```

## 3. 安裝 True Mamba

```bash
pip install -U pip
pip install -r requirements-colab-mamba.txt
```

檢查：

```bash
python - <<'PY'
import torch
from mamba_ssm import Mamba
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0))
print("mamba ok:", Mamba)
PY
```

如果這一步失敗，後面不要跑，因為就不是 true Mamba。

## 4. 準備資料

```bash
python scripts/prepare_synapse.py --generate-scribbles
```

## 5. 跑 True Mamba Hybrid

```bash
python -m weak_hybridmamba.train \
  --config configs/synapse_colab_mamba.yaml \
  --model-name weak_hybridmamba
```

因為 `configs/synapse_colab_mamba.yaml` 裡有：

```yaml
require_mamba: true
```

所以如果 Colab 沒有成功載入 `mamba-ssm`，程式會直接報錯，不會偷用 fallback。

## 6. 評估

```bash
python -m weak_hybridmamba.evaluate \
  --config configs/synapse_colab_mamba.yaml \
  --split test \
  --checkpoint outputs/colab_true_mamba/hybrid_scribble/best.pt
```

## 7. Pseudo-label 半監督

產生 pseudo-label：

```bash
python scripts/generate_pseudo_labels.py \
  --config configs/synapse_colab_mamba.yaml \
  --checkpoint outputs/colab_true_mamba/hybrid_scribble/best.pt \
  --confidence 0.7 \
  --output-dir data/pseudo_labels/colab_true_mamba
```

建立 pseudo split：

```bash
python scripts/create_pseudo_split.py \
  --pseudo-dir data/pseudo_labels/colab_true_mamba \
  --output data/processed/synapse/splits_pseudo_colab_mamba.json
```

半監督訓練可先複製 config，將：

```yaml
data:
  splits_file: data/processed/synapse/splits_pseudo_colab_mamba.json
training:
  output_dir: outputs/colab_true_mamba/hybrid_pseudo
```

再重新跑 `python -m weak_hybridmamba.train`。

## 8. 報告用說法

Colab 成功跑完後，報告可以把原本限制改成：

```text
The Colab experiments use the official mamba-ssm CUDA implementation instead of the local fallback sequence mixer.
```

但仍要保留：

```text
The downloaded labels are binary masks, not the classic Synapse 8-organ labels.
```
