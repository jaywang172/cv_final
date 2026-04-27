from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from weak_hybridmamba.data import create_loader
from weak_hybridmamba.metrics import DiceMeter
from weak_hybridmamba.models import build_model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", default="configs/synapse.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint or cfg["eval"]["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_model(checkpoint.get("cfg", cfg)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    loader = create_loader(cfg, args.split, shuffle=False, use_weak_labels=False)
    num_classes = int(cfg["model"]["num_classes"])
    ignore_index = int(cfg["loss"].get("scribble_ignore_index", 255))
    meter = DiceMeter(num_classes=num_classes, ignore_index=ignore_index)

    for batch in tqdm(loader, desc=f"eval:{args.split}"):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        logits = model(image)
        meter.update(logits, label)

    result = {
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "mean_dice": meter.mean(),
        "per_class_dice": meter.per_class(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
