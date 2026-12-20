"""Fit one physical boundary offset for ImageCAS-X -> ImageCAS."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataset_qc"))
from paired_masks import load_pair, read_split

# Include zero so the original mask is always a candidate.
OFFSETS = np.arange(-2, 2.01, 0.1).round(2)
ZERO = int(np.flatnonzero(OFFSETS == 0)[0])


def prepare(row, transition_mm=0):
    ct, target, source, _ = load_pair(ROOT, row)
    if not source.any() or not target.any():
        raise ValueError(f"Empty mask in case {row['case_id']}")
    axes = ct.affine[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    directions = axes / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
        raise ValueError(f"Sheared image grid in case {row['case_id']}")

    # Work near the source vessel. Even the largest expansion stays inside
    # this box unless it reaches the edge of the actual CT.
    margin = np.ceil((max(abs(OFFSETS)) + transition_mm) / spacing).astype(int) + 1
    box = []
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(source.any(axis=other))
        lo = max(0, occupied[0] - margin[axis])
        hi = min(source.shape[axis], occupied[-1] + margin[axis] + 1)
        box.append(slice(lo, hi))
    box = tuple(box)
    mask = xp.asarray(source[box])
    # Padding defines the space outside the CT as background for erosion.
    padded = xp.pad(mask, 1)
    inside = distance_transform_edt(padded, sampling=tuple(spacing))[1:-1, 1:-1, 1:-1]
    outside = distance_transform_edt(~mask, sampling=tuple(spacing))
    signed = xp.where(mask, inside, -outside)
    # Use the FULL target size in Dice: target branches outside this box
    # still count as missed vessels.
    return ct, box, signed, xp.asarray(target[box]), int(target.sum())


def prediction(signed, offset):
    # Distances are between voxel centres. A positive offset adds background
    # voxels within that radius; a negative offset removes the inner rim.
    if offset < 0:
        return signed > -offset
    return signed >= -offset


def score_case(row, offsets):
    _, _, signed, target, total = prepare(row)
    scores = []
    for offset in offsets:
        mask = prediction(signed, offset)
        overlap = xp.count_nonzero(mask & target)
        scores.append(2 * overlap / (xp.count_nonzero(mask) + total))
    return asnumpy(xp.stack(scores))


def score_split(rows, offsets, path, columns=None):
    scores = []
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", *(columns or [f"dice_{x:+.2f}mm" for x in offsets])])
        for i, row in enumerate(rows, 1):
            try:
                values = score_case(row, offsets)
            except Exception as error:
                raise RuntimeError(f"Could not score case {row['case_id']}") from error
            writer.writerow([row["case_id"], *values])
            scores.append(values)
            if i % 20 == 0 or i == len(rows):
                file.flush()
                print(f"{path.stem}: {i}/{len(rows)}", flush=True)
    return np.asarray(scores)


def overlay(rows, offset, out):
    # Fixed examples in manifest order, selected independently of the gain.
    fig, panels = plt.subplots(len(rows), 2, figsize=(8, 3 * len(rows)), squeeze=False)
    for row, pair in zip(rows, panels):
        ct, box, signed, target, _ = prepare(row)
        z = int(xp.argmax(target.sum(axis=(0, 1))).item())
        image = np.asarray(ct.dataobj[box[0], box[1], box[2].start + z]).T
        ref = asnumpy(target[:, :, z]).T
        spacing = ct.header.get_zooms()
        for ax, shift, title in zip(pair, (0, offset), ("Before", "After")):
            mask = asnumpy(prediction(signed[:, :, z], shift)).T
            color = np.zeros((*mask.shape, 4))
            color[ref & ~mask] = (1, .55, 0, .85)
            color[mask & ~ref] = (0, .7, 1, .85)
            color[mask & ref] = (.8, .25, .75, .85)
            ax.imshow(image, cmap="gray", origin="lower", vmin=-100, vmax=700)
            ax.imshow(color, origin="lower", interpolation="nearest")
            ax.set_aspect(spacing[1] / spacing[0])
            ax.set_title(f"{title} | case {row['case_id']} | slice {box[2].start + z}")
            ax.axis("off")
    fig.suptitle("Orange: target only   Blue: prediction only   Purple: shared")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "validation_overlays.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run 2 train and 2 validation cases")
    parser.add_argument("--mode", choices=["grid", "gradient", "diameter-only"], default="grid")
    parser.add_argument("--cpu", action="store_true", help="Use NumPy and SciPy for masks")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Sigmoid width in mm")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--cutoff", type=float, default=1.0, help="Initial diameter cutoff in mm")
    parser.add_argument("--bounds", type=float, nargs=2, default=(0., 4.), metavar=("MIN", "MAX"))
    args = parser.parse_args()
    if args.epochs < 1 or not all(np.isfinite(x) and x > 0 for x in (args.lr, args.epsilon)):
        parser.error("epochs, lr and epsilon must be positive and finite")
    smoke = args.smoke
    train = read_split(ROOT, "train")
    val = read_split(ROOT, "val")
    if smoke:
        train, val = train[:2], val[:2]
    parent = ROOT / "results" / "boundary_model"
    parent.mkdir(parents=True, exist_ok=True)
    prefix = "smoke" if smoke else "full"
    out = Path(mkdtemp(prefix=f"{prefix}_{os.getenv('SLURM_JOB_ID', 'local')}_", dir=parent))
    if args.mode == "diameter-only":
        from diameter import run
        low, high = args.bounds
        if not (0 <= low <= args.cutoff <= high < np.inf and low < high):
            parser.error("Expected finite 0 <= MIN <= cutoff <= MAX and MIN < MAX")
        print(f"Output: {out}", flush=True)
        return run(ROOT, train, val, args, out)

    global xp, asnumpy, distance_transform_edt
    if args.cpu:
        from scipy.ndimage import distance_transform_edt
        xp, asnumpy, gpu = np, np.asarray, None
    else:
        import cupy as xp
        from cupy import asnumpy
        from cupyx.scipy.ndimage import distance_transform_edt
        gpu = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"GPU: {gpu}\nOutput: {out}", flush=True)

    if args.mode == "gradient":
        from gradient import fit, summarize

        def training_scan(row):
            # Beyond this margin even at maximum expansion p < 1.2e-7.
            _, _, signed, target, total = prepare(row, 16 * args.epsilon)
            return summarize(signed, target, total, xp)

        scans = []
        for i, row in enumerate(train, 1):
            scans.append(training_scan(row))
            if i % 20 == 0 or i == len(train):
                print(f"Prepared {i}/{len(train)}", flush=True)
        model = fit(scans, args, (float(OFFSETS.min()), float(OFFSETS.max())), out)
        columns = ["dice_binary", "dice_grid_plus_1mm", "dice_learned"]
        scores = score_split(val, [0, 1, model["offset_mm"]], out / "validation_scores.csv", columns)
        summary = dict(**model, smoke=smoke, gpu=gpu, train_cases=len(train), val_cases=len(val),
                       epochs=args.epochs, mean_validation_dice=dict(zip(columns, scores.mean(axis=0))))
        report = json.dumps(summary, indent=2)
        (out / "summary.json").write_text(report + "\n")
        print(report, flush=True)
        return

    train_scores = score_split(train, OFFSETS, out / "train_scores.csv")
    curve = train_scores.mean(axis=0)  # Every case gets equal weight.
    best = min(range(len(curve)), key=lambda i: (-curve[i], abs(OFFSETS[i])))
    offset = float(OFFSETS[best])
    # Freeze the fitted value BEFORE reading validation masks.
    (out / "model.json").write_text(json.dumps({"offset_mm": offset}, indent=2))
    val_scores = score_split(val, [0] if offset == 0 else [0, offset], out / "validation_scores.csv")
    before, after = val_scores[:, 0], val_scores[:, -1]
    delta = after - before
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(OFFSETS, curve)
    axes[0].scatter(offset, curve[best], color="darkorange")
    axes[0].set(xlabel="Boundary offset (mm)", ylabel="Mean training Dice")
    axes[1].plot([0, 1], [0, 1], color="gray")
    axes[1].scatter(before, after, alpha=.65)
    axes[1].set(xlabel="Validation Dice before", ylabel="Validation Dice after",
                xlim=(0, 1), ylim=(0, 1), aspect="equal")
    fig.savefig(out / "fit_and_validation.png", dpi=160)
    plt.close(fig)
    overlay(val[:3], offset, out)
    summary = dict(smoke=smoke, gpu=gpu, train_cases=len(train), val_cases=len(val),
                   offset_mm=offset, best_at_search_limit=bool(best in (0, len(curve)-1)),
                   train_before=curve[ZERO], train_after=curve[best],
                   val_before=before.mean(), val_after=after.mean(),
                   mean_val_gain=delta.mean(), improved=int((delta > 0).sum()),
                   unchanged=int((delta == 0).sum()), worsened=int((delta < 0).sum()))
    report = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
