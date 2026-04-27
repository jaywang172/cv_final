from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

from weak_hybridmamba.data import create_loader
from weak_hybridmamba.losses import DiceCELoss
from weak_hybridmamba.metrics import DiceMeter
from weak_hybridmamba.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> float:
    model.train()
    total = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(image)
            loss = criterion(logits, label)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.item())
    return total / max(len(loader), 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> tuple[float, float]:
    model.eval()
    total = 0.0
    meter = DiceMeter(num_classes=num_classes, ignore_index=ignore_index)
    for batch in tqdm(loader, desc="val", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        logits = model(image)
        loss = criterion(logits, label)
        total += float(loss.item())
        meter.update(logits, label)
    return total / max(len(loader), 1), meter.mean()


def run(cfg: dict[str, Any]) -> None:
    set_seed(int(cfg["seed"]))
    splits_file = Path(cfg["data"]["splits_file"])
    if not splits_file.exists():
        raise FileNotFoundError(f"Missing {splits_file}. Run: python scripts/prepare_synapse.py")

    device = resolve_device(str(cfg["training"].get("device", "cuda")))
    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    use_weak_labels = cfg["data"].get("weak_label") == "scribble"
    train_loader = create_loader(cfg, "train", shuffle=True, use_weak_labels=use_weak_labels)
    val_loader = create_loader(cfg, "val", shuffle=False, use_weak_labels=False)

    model = build_model(cfg).to(device)
    num_classes = int(cfg["model"]["num_classes"])
    ignore_index = int(cfg["loss"].get("scribble_ignore_index", 255))
    criterion = DiceCELoss(
        num_classes=num_classes,
        lambda_dice=float(cfg["loss"]["lambda_dice"]),
        lambda_ce=float(cfg["loss"]["lambda_ce"]),
        ignore_index=ignore_index,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    history: list[dict[str, float]] = []
    epochs = int(cfg["training"]["epochs"])
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_loss, val_dice = validate(model, val_loader, criterion, device, num_classes, ignore_index)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_dice={val_dice:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val_dice": val_dice,
                },
                output_dir / "best.pt",
            )
        if epoch % int(cfg["training"].get("save_every", 10)) == 0:
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, output_dir / f"epoch_{epoch:03d}.pt")

        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"best validation dice: {best_dice:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Weak-HybridMamba on Synapse slices.")
    parser.add_argument("--config", default="configs/synapse.yaml")
    parser.add_argument("--model-name", default=None, help="Override model.name, e.g. unet or weak_hybridmamba")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.model_name:
        cfg["model"]["name"] = args.model_name
    run(cfg)


if __name__ == "__main__":
    main()
