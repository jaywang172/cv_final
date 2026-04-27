from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _case_id_from_image(path: Path) -> str:
    return path.name.removesuffix("_avg.nii.gz")


def _case_id_from_label(path: Path) -> str:
    return path.name.removesuffix("_avg_seg.nii.gz")


def discover_pairs(raw_dir: Path) -> tuple[list[dict[str, str]], list[str]]:
    images = {_case_id_from_image(p): p for p in raw_dir.glob("*_avg.nii.gz")}
    labels = {_case_id_from_label(p): p for p in raw_dir.glob("*_avg_seg.nii.gz")}

    paired_ids = sorted(set(images) & set(labels))
    unlabeled_ids = sorted(set(images) - set(labels))
    pairs = [
        {
            "case_id": case_id,
            "image": str(images[case_id].resolve()),
            "label": str(labels[case_id].resolve()),
        }
        for case_id in paired_ids
    ]
    return pairs, unlabeled_ids


def make_splits(
    pairs: list[dict[str, str]],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(round(n_total * train_fraction))
    n_val = int(round(n_total * val_fraction))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Synapse paired volume splits.")
    parser.add_argument("--config", default="configs/synapse.yaml")
    parser.add_argument("--generate-scribbles", action="store_true")
    parser.add_argument("--overwrite-scribbles", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = (ROOT / cfg["data"]["raw_dir"]).resolve()
    processed_dir = (ROOT / cfg["data"]["processed_dir"]).resolve()
    weak_label_dir = (ROOT / cfg["data"]["weak_label_dir"]).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)

    pairs, unlabeled_ids = discover_pairs(raw_dir)
    if not pairs:
        raise RuntimeError(f"No paired '*_avg.nii.gz' and '*_avg_seg.nii.gz' files found in {raw_dir}")

    splits = make_splits(
        pairs,
        train_fraction=float(cfg["data"]["train_fraction"]),
        val_fraction=float(cfg["data"]["val_fraction"]),
        seed=int(cfg["seed"]),
    )

    manifest = {
        "raw_dir": str(raw_dir),
        "paired_count": len(pairs),
        "unlabeled_count": len(unlabeled_ids),
        "unlabeled_case_ids": unlabeled_ids,
        "pairs": pairs,
    }

    manifest_path = processed_dir / "manifest.json"
    splits_path = processed_dir / "splits.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    if args.generate_scribbles:
        from weak_hybridmamba.weak_labels import generate_scribble_file

        weak_label_dir.mkdir(parents=True, exist_ok=True)
        for pair in pairs:
            output_path = weak_label_dir / Path(pair["label"]).name
            if output_path.exists() and not args.overwrite_scribbles:
                continue
            generate_scribble_file(pair["label"], output_path)

    print(f"paired volumes: {len(pairs)}")
    print(f"unlabeled image-only volumes: {len(unlabeled_ids)}")
    print(f"train/val/test: {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}")
    print(f"wrote: {manifest_path}")
    print(f"wrote: {splits_path}")
    if args.generate_scribbles:
        print(f"scribble labels: {weak_label_dir}")


if __name__ == "__main__":
    main()
