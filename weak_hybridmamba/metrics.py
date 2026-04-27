from __future__ import annotations

import numpy as np
import torch


def dice_per_class(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    pred = logits.argmax(dim=1)
    valid = target != ignore_index
    scores: list[float] = []
    for class_id in range(1, num_classes):
        pred_c = (pred == class_id) & valid
        target_c = (target == class_id) & valid
        denom = pred_c.sum().item() + target_c.sum().item()
        if denom == 0:
            scores.append(np.nan)
        else:
            inter = (pred_c & target_c).sum().item()
            scores.append((2.0 * inter) / denom)
    return np.asarray(scores, dtype=np.float32)


class DiceMeter:
    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.values: list[np.ndarray] = []

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        self.values.append(
            dice_per_class(
                logits.detach().cpu(),
                target.detach().cpu(),
                self.num_classes,
                self.ignore_index,
            )
        )

    def mean(self) -> float:
        if not self.values:
            return 0.0
        stacked = np.stack(self.values, axis=0)
        return float(np.nanmean(stacked))

    def per_class(self) -> list[float]:
        if not self.values:
            return []
        stacked = np.stack(self.values, axis=0)
        return [float(x) for x in np.nanmean(stacked, axis=0)]
