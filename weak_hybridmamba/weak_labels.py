from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.morphology import skeletonize


IGNORE_INDEX = 255


def make_scribble_volume(
    label_volume: np.ndarray,
    ignore_index: int = IGNORE_INDEX,
    background_stride: int = 16,
) -> np.ndarray:
    """Convert full masks into sparse scribble labels.

    Foreground classes become slice-wise skeletons. A sparse background grid is
    kept so partial cross entropy can still learn the background class.
    """
    label_volume = label_volume.astype(np.int16)
    scribble = np.full(label_volume.shape, ignore_index, dtype=np.uint8)

    for z in range(label_volume.shape[-1]):
        label_slice = label_volume[..., z]
        background = label_slice == 0
        scribble[::background_stride, ::background_stride, z][
            background[::background_stride, ::background_stride]
        ] = 0

        for class_id in np.unique(label_slice):
            if class_id == 0:
                continue
            mask = label_slice == class_id
            if not mask.any():
                continue
            skeleton = skeletonize(mask)
            if not skeleton.any():
                coords = np.argwhere(mask)
                y, x = coords[len(coords) // 2]
                skeleton[y, x] = True
            scribble[..., z][skeleton] = int(class_id)

    return scribble


def generate_scribble_file(
    label_path: str | Path,
    output_path: str | Path,
    ignore_index: int = IGNORE_INDEX,
    background_stride: int = 16,
) -> Path:
    label_path = Path(label_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nii = nib.load(str(label_path))
    label = np.asarray(nii.dataobj)
    scribble = make_scribble_volume(
        label,
        ignore_index=ignore_index,
        background_stride=background_stride,
    )
    nib.save(nib.Nifti1Image(scribble, nii.affine, nii.header), str(output_path))
    return output_path
