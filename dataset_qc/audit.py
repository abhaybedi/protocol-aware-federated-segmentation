"""Audit the saved split and plot alignment examples without editing any input."""

import csv
import os
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from paired_masks import PROJECT, SPLIT_COUNTS, load_pair


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def centers(path, ct, mask):
    # A VTK file carries points but often omits the medical coordinate convention.
    # Compare both common millimeter conventions and label each result explicitly.
    import pyvista as pv
    points = np.asarray(pv.read(path).points)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Empty or nonfinite centerline")
    result = {}
    indices = {}
    for name, sign in (("RAS", [1, 1, 1]), ("LPS", [-1, -1, 1])):
        vox = np.rint(nib.affines.apply_affine(np.linalg.inv(ct.affine), points * sign)).astype(int)
        inside = ((vox >= 0) & (vox < mask.shape)).all(axis=1)
        result[name] = round(mask[tuple(vox[inside].T)].sum() / len(points), 5)
        indices[name] = vox[inside]
    return result, indices


def picture(path, ct, a, b, points):
    # Use one native slice containing many labeled voxels so fine vessels are visible.
    z = int((a | b).sum(axis=(0, 1)).argmax())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    union = np.argwhere(a[:, :, z] | b[:, :, z])
    for ax, title in zip(axes, ("Paired masks", "Centerline as RAS", "Centerline as LPS")):
        ax.imshow(np.asarray(ct.dataobj[:, :, z]).T, cmap="gray", origin="lower", vmin=-100, vmax=700)
        if title == "Paired masks":
            rgb = np.zeros((*a.shape[:2], 4))
            left, right = a[:, :, z], b[:, :, z]
            for region, color in ((left & ~right, "orange"), (right & ~left, "deepskyblue"), (left & right, "orchid")):
                rgb[region] = matplotlib.colors.to_rgba(color, .85)
            ax.imshow(rgb.transpose(1, 0, 2), origin="lower", interpolation="nearest")
        else:
            if b[:, :, z].any():
                ax.contour(b[:, :, z].T, levels=[.5], colors=["deepskyblue"], linewidths=.7)
            name = title[-3:]
            if name in points:
                p = points[name]
                p = p[p[:, 2] == z]
                ax.scatter(p[:, 0], p[:, 1], s=5, color="yellow")
            else:
                title += " (unavailable)"
        if len(union):
            lo, hi = union.min(axis=0)-10, union.max(axis=0)+10
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
        ax.set_aspect(ct.header.get_zooms()[1]/ct.header.get_zooms()[0])
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{path.stem} | Native slice {z}")
    fig.text(.5, .02, "Orange: ImageCAS only     Blue: ImageCAS-X only     Purple: shared     Yellow: centerline points", ha="center")
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def run_audit(out):
    rows = read(PROJECT / "splits/paired_cases.csv")
    out.mkdir()
    print(f"Writing audit to {out}", flush=True)
    groups = defaultdict(list)
    issues = []
    counts = Counter()
    for r in rows:
        r["split"] = {"validation": "val"}.get(r["split"], r["split"])
        counts[r["split"]] += 1
        for key in ("case_id", "patient_id", "ct", "imagecas_mask", "imagecas_x_mask"):
            value = r.get(key, "").strip()
            if key in ("ct", "imagecas_mask", "imagecas_x_mask") and value:
                # Compare path strings only. Even test-file headers stay closed.
                value = os.path.normpath(PROJECT / value)
            if value:
                groups[key, value].append(f"{r['case_id']} ({r['split']})")
            elif key != "patient_id":
                issues.append(f"Missing {key} for {r}")
    for (key, value), cases in groups.items():
        if len(cases) > 1:
            issues.append(f"Repeated {key} {value}: {', '.join(cases)}")
    if counts != SPLIT_COUNTS:
        issues.append(f"Unexpected split counts: {dict(counts)}")
    if not all(r.get("patient_id", "").strip() for r in rows):
        issues.append("Patient identity coverage incomplete. Confirm from source that each case ID represents a distinct patient.")
    print(dict(counts), flush=True)
    (out / "manifest_review.txt").write_text("\n".join([str(dict(counts)), *issues])+"\n")

    # Optional mapping for projects whose paired manifest lacks centerline paths.
    mapping = Path(__file__).with_name("centerline_paths.csv")
    extra = {}
    if mapping.exists():
        for r in read(mapping):
            if r["case_id"] in extra:
                raise ValueError(f"Duplicate centerline mapping for {r['case_id']}")
            extra[r["case_id"]] = r["centerline"]
    fields = ["case_id", "split", "mask_check", "grid_units", "spacing", "ct_hash",
              "centerline_check", "RAS", "LPS", "imagecas_mm3", "imagecas_x_mm3"]
    summaries = []
    hashes = defaultdict(list)
    sampled = Counter()
    with (out / "cases.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            split = row["split"]
            if split not in ("train", "val"):
                continue
            case = row["case_id"]
            rec = dict(case_id=case, split=split, centerline_check="unavailable")
            points = {}
            try:
                ct, a, b, voxel_mm3 = load_pair(PROJECT, row)
                # Reuse these volumes for the baseline plot after the audit.
                rec["imagecas_mm3"] = np.count_nonzero(a) * voxel_mm3
                rec["imagecas_x_mm3"] = np.count_nonzero(b) * voxel_mm3
                rec.update(mask_check="ok" if a.any() and b.any() else "empty mask",
                           spacing=str(ct.header.get_zooms()[:3]),
                           grid_units=ct.header.get_xyzt_units()[0])
                # Hash decoded CT intensities in a fixed order, independent of compression.
                data = np.asarray(ct.dataobj)
                h = hashlib.sha256(str(data.shape).encode())
                for plane in data:
                    h.update(np.asarray(plane, dtype="<f8").tobytes())
                del data
                rec["ct_hash"] = h.hexdigest()
                hashes[h.hexdigest()].append(f"{case} ({split})")
                link = extra.get(case) or next((row[k] for k in ("centerline", "centerline_path", "vtk", "imagecas_x_centerline") if row.get(k)), None)
                if link:
                    try:
                        scores, points = centers(PROJECT/link, ct, b)
                        rec.update(scores, centerline_check="review coordinate convention")
                    except Exception as error:
                        rec["centerline_check"] = str(error)
                if sampled[split] < 3:
                    sampled[split] += 1
                    picture(out / f"{split}_{sampled[split]}_case_{int(case)}.png", ct, a, b, points)
            except Exception as error:
                rec["mask_check"] = f"Review: {error}"
            writer.writerow(rec)
            file.flush()
            summaries.append(rec)
            if len(summaries) % 25 == 0:
                print(f"Checked {len(summaries)} cases", flush=True)
    duplicates = [", ".join(items) for items in hashes.values() if len(items)>1]
    (out/"duplicate_scans.txt").write_text("\n".join(duplicates or ["No repeated CT voxel hashes among successfully hashed scans."])+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].bar(["Train", "Validation", "Test"], [counts[k] for k in SPLIT_COUNTS])
    axes[0].set(title="Manifest rows", ylabel="Cases")
    for convention in ("RAS", "LPS"):
        values = [r[convention] for r in summaries if convention in r]
        if values:
            axes[1].hist(values, bins=np.linspace(0,1,16), alpha=.55, label=convention)
    if axes[1].has_data():
        axes[1].legend()
    else:
        axes[1].text(.5,.5,"No centerlines measured",ha="center",transform=axes[1].transAxes)
    axes[1].set(title="Centerline points inside ImageCAS-X", xlabel="Fraction of points", ylabel="Cases", xlim=(0,1))
    fig.savefig(out/"audit_overview.png", dpi=150)
    plt.close(fig)
    print(f"Finished {len(summaries)} case rows. Review findings in {out}.")
