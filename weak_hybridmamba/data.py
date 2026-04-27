from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@lru_cache(maxsize=64)
def _load_nifti(path: str) -> np.ndarray:
    return np.asarray(nib.load(path).dataobj)


def _normalize_slice(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, [0.5, 99.5])
    image = np.clip(image, lo, hi)
    std = float(image.std())
    if std < 1e-6:
        return image - float(image.mean())
    return (image - float(image.mean())) / std


def _resize_image(image: torch.Tensor, size: int) -> torch.Tensor:
    image = image.unsqueeze(0)
    image = F.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)
    return image.squeeze(0)


def _resize_label(label: torch.Tensor, size: int) -> torch.Tensor:
    label = label.unsqueeze(0).unsqueeze(0).float()
    label = F.interpolate(label, size=(size, size), mode="nearest")
    return label.squeeze(0).squeeze(0).long()


def read_split(splits_file: str | Path, split: str) -> list[dict[str, Any]]:
    with Path(splits_file).open("r", encoding="utf-8") as f:
        splits = json.load(f)
    if split not in splits:
        raise KeyError(f"Unknown split '{split}'. Available: {sorted(splits)}")
    return splits[split]


class SynapseSliceDataset(Dataset):
    """2D slice dataset built from paired Synapse NIfTI volumes."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        image_size: int = 224,
        min_label_pixels: int = 16,
        weak_label_dir: str | Path | None = None,
        use_weak_labels: bool = False,
        augment: bool = False,
    ) -> None:
        self.pairs = pairs
        self.image_size = image_size
        self.weak_label_dir = Path(weak_label_dir) if weak_label_dir else None
        self.use_weak_labels = use_weak_labels
        self.augment = augment
        self.items = self._build_slice_index(min_label_pixels)

    def _build_slice_index(self, min_label_pixels: int) -> list[tuple[int, int]]:
        items: list[tuple[int, int]] = []
        for pair_idx, pair in enumerate(self.pairs):
            label = _load_nifti(pair["label"])
            if label.ndim != 3:
                raise ValueError(f"Expected 3D label volume, got {label.shape}: {pair['label']}")
            for z in range(label.shape[-1]):
                valid_foreground = (label[..., z] > 0) & (label[..., z] != 255)
                if int(valid_foreground.sum()) >= min_label_pixels:
                    items.append((pair_idx, z))
        if not items:
            raise RuntimeError("No labeled slices found. Check label paths and min_label_pixels.")
        return items

    def __len__(self) -> int:
        return len(self.items)

    def _label_path(self, pair: dict[str, Any]) -> str:
        if not self.use_weak_labels or self.weak_label_dir is None:
            return pair["label"]
        weak_path = self.weak_label_dir / Path(pair["label"]).name
        return str(weak_path if weak_path.exists() else pair["label"])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        pair_idx, z = self.items[index]
        pair = self.pairs[pair_idx]

        image = _load_nifti(pair["image"])[..., z]
        label = _load_nifti(self._label_path(pair))[..., z]

        image_t = torch.from_numpy(_normalize_slice(image)).unsqueeze(0)
        label_t = torch.from_numpy(label.astype(np.int64))
        image_t = _resize_image(image_t, self.image_size)
        label_t = _resize_label(label_t, self.image_size)

        if self.augment:
            if random.random() < 0.5:
                image_t = torch.flip(image_t, dims=[2])
                label_t = torch.flip(label_t, dims=[1])
            if random.random() < 0.5:
                image_t = torch.flip(image_t, dims=[1])
                label_t = torch.flip(label_t, dims=[0])

        return {
            "image": image_t.float(),
            "label": label_t.long(),
            "case_id": pair["case_id"],
            "slice": torch.tensor(z, dtype=torch.long),
        }


def create_loader(
    cfg: dict[str, Any],
    split: str,
    shuffle: bool,
    use_weak_labels: bool = False,
) -> DataLoader:
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    pairs = read_split(data_cfg["splits_file"], split)
    dataset = SynapseSliceDataset(
        pairs=pairs,
        image_size=int(data_cfg["image_size"]),
        min_label_pixels=int(data_cfg["min_label_pixels"]),
        weak_label_dir=data_cfg.get("weak_label_dir"),
        use_weak_labels=use_weak_labels,
        augment=split == "train",
    )
    return DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=shuffle,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
