"""Prune ImageCAS-X foreground using centerline diameters in mm."""

import csv
import json

import numpy as np
import torch
from nibabel.affines import apply_affine
from scipy.spatial import cKDTree

from gradient import fit, summarize


def read_points(path):
    # ImageCAS-X uses legacy binary VTK, with big-endian LPS coordinates.
    with path.open("rb") as file:
        header = [file.readline().strip() for _ in range(5)]
        if header[2:4] != [b"BINARY", b"DATASET POLYDATA"]:
            raise ValueError("unexpected VTK header")
        key, count, dtype = header[4].split()
        if key != b"POINTS" or dtype not in (b"float", b"double"):
            raise ValueError("unexpected VTK points")
        points = np.fromfile(file, ">f4" if dtype == b"float" else ">f8", 3 * int(count))
        if not len(points) or not np.isfinite(points).all():
            raise ValueError("empty or invalid points")
        return points.reshape(int(count), 3) * [-1., -1., 1.]


def aligned_points(points, labels, affine):
    voxels = np.rint(apply_affine(np.linalg.inv(affine), points)).astype(int)
    valid = ((voxels >= 0) & (voxels < labels.shape)).all(axis=1)
    valid[valid] = labels[tuple(voxels[valid].T)] > 0
    return points[valid], labels[tuple(voxels[valid].T)]


def boundary_tree(labels, voxels, affine):
    # Approximate the merged surface by exposed voxel face centers. Internal
    # segment interfaces must not shrink the estimated radius.
    padded = np.pad(labels > 0, 1)
    faces = []
    for step in np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int))):
        exposed = ~padded[tuple((voxels + 1 + step).T)]
        faces.append(voxels[exposed] + step / 2)
    return cKDTree(apply_affine(affine, np.vstack(faces)))


def diameters(labels, affine, points, segments):
    voxels = np.argwhere(labels > 0)
    ids = labels[tuple(voxels.T)]
    world = apply_affine(affine, voxels)
    widths = 2 * boundary_tree(labels, voxels, affine).query(points)[0]
    # Preserve unsupported foreground for both soft and hard predictions.
    result = np.full(len(ids), np.inf)
    missing = []
    for label in np.unique(ids):
        samples = segments == label
        if not samples.any():
            missing.append(int(label))
            continue
        selected = ids == label
        nearest = cKDTree(points[samples]).query(world[selected])[1]
        result[selected] = widths[samples][nearest]
    return result, missing


def prepare(root, row, writer):
    from paired_masks import load_pair

    ct, target, labels, _ = load_pair(root, row, keep_labels=True)
    case = row["case_id"]
    folder = (root / row["imagecas_x_mask"]).parent.parent / "centerlines"
    samples, fractions, errors = [], [], []
    for side in ("left", "right"):
        try:
            points = read_points(folder / f"{case}.coronary_{side}_centerline.vtk")
            inside, ids = aligned_points(points, labels, ct.affine)
            fraction = len(inside) / len(points)
            samples.append((inside, ids))
            if fraction < .95:
                errors.append(f"{side} misaligned ({fraction:.2%} inside)")
        except (OSError, ValueError) as error:
            fraction = 0.
            errors.append(f"{side} {error}")
        fractions.append(fraction)
    if errors:
        writer.writerow([case, row["split"], *fractions, "", "", " | ".join(errors)])
        print(case, errors, flush=True)
        return None

    points, ids = (np.concatenate(group) for group in zip(*samples))
    values, missing = diameters(labels, ct.affine, points, ids)
    uncovered = int(np.isinf(values).sum())
    writer.writerow([case, row["split"], *fractions, missing, uncovered, ""])
    if uncovered:
        print(f"Case {case}: preserving {uncovered} voxels without samples in {missing}", flush=True)
    return values, target[labels > 0], int(target.sum())


def cache_scans(root, rows, out, device):
    scans, validation = [], []
    with (out / "coverage.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "split", "left_inside", "right_inside",
                         "unsupported_labels", "unsupported_voxels", "error"])
        for index, row in enumerate(rows, 1):
            scan = prepare(root, row, writer)
            file.flush()
            if scan is None:
                continue
            values, target, total = scan
            if row["split"] == "train":
                # Cache exact diameter counts once. Background has zero mass.
                all_counts, overlap, _ = summarize(values, target, total, np)
                scans.append((tuple(x.to(device) for x in all_counts),
                              tuple(x.to(device) for x in overlap), total))
            else:
                validation.append((row["case_id"], values, target, total))
            if index % 20 == 0:
                print(f"Prepared {index}/{len(rows)}", flush=True)
    if len(scans) + len(validation) != len(rows):
        raise ValueError("Missing or misaligned centerlines. Review coverage.csv before fitting.")
    return scans, validation


def retain(values, cutoff):
    return values >= cutoff


def evaluate(validation, cutoff, out):
    scores = []
    with (out / "validation_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "dice_binary", "dice_pruned", "foreground", "removed", "removed_fraction"])
        for case, values, target, total in validation:
            keep = retain(values, cutoff)
            count = len(values)
            removed = count - int(keep.sum())
            before = 2 * int(target.sum()) / (count + total)
            after = 2 * int(target[keep].sum()) / (count - removed + total)
            writer.writerow([case, before, after, count, removed, removed / count])
            scores.append((before, after, count, removed))
    before, after, counts, removed = np.asarray(scores).T
    return dict(val_before=before.mean(), val_after=after.mean(), mean_val_gain=(after-before).mean(),
                improved=int((after > before).sum()), worsened=int((after < before).sum()),
                unchanged=int((after == before).sum()), removed_voxels=int(removed.sum()),
                removed_fraction=removed.sum() / counts.sum())


def run(root, train, val, args, out):
    device = "cpu" if args.cpu else "cuda"
    gpu = None if args.cpu else torch.cuda.get_device_name()
    scans, validation = cache_scans(root, train + val, out, device)
    model = fit(scans, args, args.bounds, out, diameter=True)
    metrics = evaluate(validation, model["cutoff_mm"], out)
    report = json.dumps(dict(**model, **metrics, smoke=args.smoke, gpu=gpu,
                             train_cases=len(train), val_cases=len(val), epochs=args.epochs), indent=2)
    (out / "summary.json").write_text(report + "\n")
    print(report, flush=True)
