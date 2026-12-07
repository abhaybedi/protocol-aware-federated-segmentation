"""Summarize the saved training Dice scores and compare paired vessel volumes."""

import csv

import numpy as np

from overlays import COLORS, draw_case
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from paired_masks import PROJECT, read_split


def read_scores(path, training_ids):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    scores = {row["case_id"]: float(row["dice"]) for row in rows}
    if len(scores) != len(rows) or scores.keys() != training_ids:
        raise ValueError("Expected one baseline Dice score per training case.")
    if any(not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Baseline Dice must be finite and between 0 and 1.")
    return scores


def write_report(stage, audit_csv):
    train = {row["case_id"]: row for row in read_split(PROJECT, "train")}
    results = PROJECT / "results"
    scores = read_scores(results / "baseline_train_dice.csv", train.keys())
    with audit_csv.open(newline="") as file:
        audited = {row["case_id"]: row for row in csv.DictReader(file) if row["split"] == "train"}
    failed = [case for case in train if audited.get(case, {}).get("mask_check") != "ok"]
    if failed:
        raise ValueError(f"{len(failed)} training cases need review. See {audit_csv}")
    stage.mkdir()

    # Compute physical volumes using the voxel volume from the shared CT grid.
    volumes = []
    with (stage / "paired_volumes.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case_id", "saved_dice", "imagecas_mm3", "imagecas_x_mm3"))
        for case in train:
            row = audited[case]
            pair = float(row["imagecas_mm3"]), float(row["imagecas_x_mm3"])
            volumes.append(pair)
            writer.writerow((case, scores[case], *pair))

    dice = np.array(list(scores.values()))
    ordered = sorted(scores, key=lambda case: (scores[case], case))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    axes[0].hist(dice, bins=np.linspace(0, 1, 21), color="steelblue")
    axes[0].set(xlabel="Dice", ylabel="Training cases", title="Case distribution", xlim=(0, 1))
    axes[1].boxplot(dice)
    axes[1].set(ylabel="Dice", title="Median and spread", ylim=(0, 1), xticks=[])
    a_volume, b_volume = np.asarray(volumes).T
    limit = max(a_volume.max(), b_volume.max(), 1)
    axes[2].plot([0, limit], [0, limit], color="gray")
    axes[2].scatter(a_volume, b_volume, alpha=0.45, s=12)
    axes[2].set(xlabel="ImageCAS (mm³)", ylabel="ImageCAS-X (mm³)",
                title="Paired vessel volumes", aspect="equal")
    fig.savefig(stage / "baseline_charts.png", dpi=160)
    plt.close(fig)

    statistics = {
        "cases": len(dice),
        "mean_dice": dice.mean(),
        "median_dice": np.median(dice),
        "sample_sd_dice": dice.std(ddof=1),
        "min_dice": dice.min(),
        "max_dice": dice.max(),
        "median_volume_difference_x_minus_original_mm3": np.median(b_volume - a_volume),
    }
    with (stage / "summary.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("metric", "value"))
        writer.writerows(statistics.items())

    # Reuse the project's overlay layout and record the selected slices.
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    with (stage / "overlay_slices.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("group", "case_id", "saved_dice", "slice_fraction", "canonical_z_index"))
        for panels, (group, quantile) in zip(axes, (("Low", .1), ("Typical", .5), ("High", .9))):
            case = ordered[round(quantile * (len(ordered) - 1))]
            writer.writerows(draw_case(panels, train[case], group, scores[case]))
    fig.legend(handles=[Patch(color=color, label=name) for name, color in COLORS.items()],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(stage / "baseline_overlays.png", dpi=160)
    plt.close(fig)

    print(f"Median training Dice: {np.median(dice):.2%}")
