"""Compare the two coronary masks on three slices from each of three training cases."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Woody can save the figure without opening a window.
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]  # This file lives in fedLen/scripts/.
COLORS = {"ImageCAS only": "darkorange", "ImageCAS-X only": "deepskyblue",
          "Overlap": "orchid"}


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_case(row):
    import nibabel as nib

    # Reorient all three volumes the same way so the last axis runs inferior to superior.
    def load(column):
        return nib.as_closest_canonical(nib.load(PROJECT / row[column]))

    ct = load("ct")
    original = load("imagecas_mask")
    revised = load("imagecas_x_mask")
    for mask in (original, revised):
        if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Case {row['case_id']}: CT and mask grids differ.")

    # Use exactly the same foreground definitions as the baseline Dice calculation.
    a = np.asarray(original.dataobj) > 0
    labels = np.asarray(revised.dataobj)
    b = (labels >= 1) & (labels <= 14)
    return ct.dataobj, ct.header.get_zooms()[:2], a, b


def draw_case(axes, row, group, dice):
    ct, (dx, dy), a, b = load_case(row)
    union = a | b
    occupied = np.flatnonzero(union.any(axis=(0, 1)))
    if not occupied.size:
        raise ValueError(f"Case {row['case_id']}: both masks are empty.")

    # Crop around everything either dataset labeled. Keep the same zoom across the row.
    x = np.flatnonzero(union.any(axis=(1, 2)))
    y = np.flatnonzero(union.any(axis=(0, 2)))
    sx = slice(max(0, x[0] - 15), min(a.shape[0], x[-1] + 16))
    sy = slice(max(0, y[0] - 15), min(a.shape[1], y[-1] + 16))

    records = []
    for ax, fraction in zip(axes, (0.25, 0.50, 0.75)):
        # Sample the labeled slices only, avoiding empty slices above or below the heart.
        z = int(occupied[round(fraction * (len(occupied) - 1))])
        image = np.asarray(ct[sx, sy, z]).T
        original = a[sx, sy, z].T
        revised = b[sx, sy, z].T

        overlay = np.zeros((*image.shape, 4))
        for region, color in zip((original & ~revised, revised & ~original,
                                  original & revised), COLORS.values()):
            overlay[region] = matplotlib.colors.to_rgba(color, alpha=0.8)

        ax.imshow(image, cmap="gray", vmin=-100, vmax=700, origin="lower")
        ax.imshow(overlay, origin="lower", interpolation="nearest")
        ax.set_aspect(dy / dx)  # Keep the physical proportions of the CT slice.
        ax.set_title(f"{group} · Case {row['case_id']} · 3D Dice {dice:.1%}\nSlice {z}")
        ax.axis("off")
        records.append((group, row["case_id"], dice, fraction, z))
    return records


def main():
    results = PROJECT / "results"
    patients = read_rows(PROJECT / "splits/paired_cases.csv")
    train = {p["case_id"]: p for p in patients if p["split"] == "train"}
    scores = read_rows(results / "baseline_train_dice.csv")
    if len(scores) < 3 or len(scores) != len(train) or {r["case_id"] for r in scores} != set(train):
        raise ValueError("Expected one baseline score for every training case.")

    # Take the cases nearest the 10th, 50th and 90th percentile ranks.
    scores.sort(key=lambda r: float(r["dice"]))
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    records = []
    for panels, (group, rank) in zip(axes, [("Low", .10), ("Typical", .50), ("High", .90)]):
        score = scores[round(rank * (len(scores) - 1))]
        patient = train[score["case_id"]]
        print(f"{group}: case {patient['case_id']}", flush=True)
        records.extend(draw_case(panels, patient, group, float(score["dice"])))

    legend = [Patch(color=color, label=name) for name, color in COLORS.items()]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .05, 1, 1))
    figure = results / "baseline_training_overlays.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)

    # Record the exact slices so each panel can be traced back to the scan.
    with figure.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "case_id", "whole_volume_dice", "slice_fraction", "canonical_z_index"])
        writer.writerows(records)
    print(f"Saved {figure} and its companion CSV.")


if __name__ == "__main__":
    main()

