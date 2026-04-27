from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Append pseudo-labeled image-only volumes to the training split.")
    parser.add_argument("--manifest", default="data/processed/synapse/manifest.json")
    parser.add_argument("--splits", default="data/processed/synapse/splits.json")
    parser.add_argument("--pseudo-dir", default="data/pseudo_labels/synapse")
    parser.add_argument("--output", default="data/processed/synapse/splits_pseudo.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    raw_dir = Path(manifest["raw_dir"])
    pseudo_dir = Path(args.pseudo_dir)

    pseudo_pairs = []
    for case_id in manifest["unlabeled_case_ids"]:
        image_path = raw_dir / f"{case_id}_avg.nii.gz"
        label_path = pseudo_dir / f"{case_id}_pseudo_seg.nii.gz"
        if not image_path.exists() or not label_path.exists():
            continue
        pseudo_pairs.append(
            {
                "case_id": f"{case_id}_pseudo",
                "image": str(image_path.resolve()),
                "label": str(label_path.resolve()),
            }
        )

    augmented = {
        "train": splits["train"] + pseudo_pairs,
        "val": splits["val"],
        "test": splits["test"],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(augmented, indent=2), encoding="utf-8")

    print(f"pseudo pairs appended: {len(pseudo_pairs)}")
    print(f"train/val/test: {len(augmented['train'])}/{len(augmented['val'])}/{len(augmented['test'])}")
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
