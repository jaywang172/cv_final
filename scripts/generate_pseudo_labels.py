from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weak_hybridmamba.data import _normalize_slice  # noqa: E402
from weak_hybridmamba.models import build_model  # noqa: E402


@torch.no_grad()
def predict_volume(
    model: torch.nn.Module,
    volume: np.ndarray,
    image_size: int,
    confidence: float,
    device: torch.device,
    ignore_index: int,
) -> np.ndarray:
    output = np.full(volume.shape, ignore_index, dtype=np.uint8)
    for z in range(volume.shape[-1]):
        image = torch.from_numpy(_normalize_slice(volume[..., z])).float()[None, None]
        image = F.interpolate(image, size=(image_size, image_size), mode="bilinear", align_corners=False)
        probs = torch.softmax(model(image.to(device)), dim=1)
        probs = F.interpolate(probs, size=volume.shape[:2], mode="bilinear", align_corners=False)
        conf, pred = probs.max(dim=1)
        pred_np = pred.squeeze(0).cpu().numpy().astype(np.uint8)
        conf_np = conf.squeeze(0).cpu().numpy()
        pred_np[conf_np < confidence] = ignore_index
        output[..., z] = pred_np
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate confidence-filtered pseudo labels.")
    parser.add_argument("--config", default="configs/synapse.yaml")
    parser.add_argument("--checkpoint", default="outputs/synapse/best.pt")
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--output-dir", default="data/pseudo_labels/synapse")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest_path = Path(cfg["data"]["processed_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_dir = Path(manifest["raw_dir"])
    image_paths = [raw_dir / f"{case_id}_avg.nii.gz" for case_id in manifest["unlabeled_case_ids"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(checkpoint.get("cfg", cfg)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ignore_index = int(cfg["loss"].get("scribble_ignore_index", 255))
    image_size = int(cfg["data"]["image_size"])

    for image_path in image_paths:
        nii = nib.load(str(image_path))
        volume = np.asarray(nii.dataobj)
        pseudo = predict_volume(model, volume, image_size, args.confidence, device, ignore_index)
        output_path = output_dir / image_path.name.replace("_avg.nii.gz", "_pseudo_seg.nii.gz")
        nib.save(nib.Nifti1Image(pseudo, nii.affine, nii.header), str(output_path))
        print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
