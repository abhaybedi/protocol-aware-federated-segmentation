"""Run from the Woody project with python dataset_qc/run.py."""

import csv
from pathlib import Path
from tempfile import mkdtemp

from audit import run_audit
from baseline import write_report
from paired_masks import PROJECT


def check_columns(path, required):
    with path.open(newline="") as file:
        missing = required.difference(csv.DictReader(file).fieldnames or [])
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")


def main():
    results = PROJECT / "results"
    manifest = PROJECT / "splits/paired_cases.csv"
    scores = results / "baseline_train_dice.csv"
    check_columns(manifest, {"case_id", "split", "ct", "imagecas_mask", "imagecas_x_mask"})
    check_columns(scores, {"case_id", "dice"})

    # Keep every run together. An interrupted job leaves its partial audit here.
    output = Path(mkdtemp(prefix="dataset_qc_", dir=results))
    audit = output / "audit"
    print(f"Results folder: {output}", flush=True)
    run_audit(audit)
    write_report(output / "baseline", audit / "cases.csv")
    print(f"Finished. Open {audit / 'manifest_review.txt'} and {output / 'baseline/baseline_charts.png'}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Could not finish: {error}") from error
