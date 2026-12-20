"""Read paired masks in their original CT grid."""

import csv
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
SPLIT_COUNTS = {"train": 560, "val": 80, "test": 160}


def read_split(project, split):
    with (project / "splits/paired_cases.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    # Accept both spellings of validation while keeping the official assignments.
    for row in rows:
        if row["split"] == "validation":
            row["split"] = "val"
    if Counter(row["split"] for row in rows) != SPLIT_COUNTS:
        raise ValueError(f"Expected split counts {SPLIT_COUNTS}.")
    ids = [row["case_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not item or not item.isascii() or not item.isdecimal() for item in ids):
        raise ValueError("Expected unique numeric case IDs across all splits.")
    if split not in ("train", "val"):
        raise ValueError("Choose train or val.")
    return [row for row in rows if row["split"] == split]


def load_pair(project, row, *, keep_labels=False):
    ct, original, revised = (
        nib.load(project / row[column])
        for column in ("ct", "imagecas_mask", "imagecas_x_mask")
    )
    case = row["case_id"]
    voxel_mm3 = abs(float(np.linalg.det(ct.affine[:3, :3])))
    if len(ct.shape) != 3 or not np.isfinite(ct.affine).all() or voxel_mm3 <= 0:
        raise ValueError(f"Case {case}: invalid 3D CT grid.")
    if any(img.header.get_xyzt_units()[0] not in ("mm", "unknown")
           for img in (ct, original, revised)):
        raise ValueError(f"Case {case}: expected spatial coordinates in millimeters.")
    for mask in (original, revised):
        if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Case {case}: CT and mask grids differ.")

    # Keep the native CT grid. Read mask data only, since grid checks use CT metadata.
    original_data = np.asarray(original.dataobj)
    revised_data = np.asarray(revised.dataobj)
    if not np.isin(original_data, (0, 1)).all():
        raise ValueError(f"Case {case}: ImageCAS has values outside 0 and 1.")
    if not np.isin(revised_data, np.arange(15)).all():
        raise ValueError(f"Case {case}: ImageCAS-X has values outside 0 through 14.")
    source = revised_data if keep_labels else revised_data > 0
    return ct, original_data > 0, source, voxel_mm3
