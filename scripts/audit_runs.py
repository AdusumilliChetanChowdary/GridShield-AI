"""Recompute all archived runs, including previous Windows and Linux experiments."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import verify_run, read_saved_metrics


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Run", "Dataset", "Rows", "System", "Accuracy", "Errors", "Verification"])
    failed = 0
    for directory in sorted((ROOT / "reports/runs").glob("*")):
        if not directory.is_dir():
            continue
        try:
            if directory.is_symlink():
                raise ValueError("Expected local run directory.")
            result = verify_run(directory)
            metrics = read_saved_metrics(directory)
            writer.writerow([result["run_id"], metrics["dataset_filename"], result["rows"],
                             metrics.get("system_name",metrics["semantic_backend"]),
                             format(metrics["accuracy"], ".4%"), metrics["error_count"], "Passed"])
        except (KeyError, ValueError, OSError, TypeError, AttributeError) as exc:
            failed += 1
            writer.writerow([directory.name, "", "", "", "", "", "Failed"])
            print(f"{directory.name}: {exc}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
