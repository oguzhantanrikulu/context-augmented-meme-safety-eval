"""Read-only consistency check of archived summaries; does not rerun models."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit():
    with (ROOT / "results/trained/per_experiment_metrics.csv").open() as handle:
        runs = list(csv.DictReader(handle))
    identities = [(row["dataset"], row["experiment"]) for row in runs]
    if len(set(identities)) != len(identities):
        raise ValueError("Repeated dataset/experiment identity")
    for row in runs:
        for key in ("auroc", "avg_prec", "f1@0.5"):
            value = float(row[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key} in {row['experiment']}")
    with (ROOT / "results/trained/best_per_dataset.csv").open() as handle:
        best = list(csv.DictReader(handle))
    for row in best:
        expected = max(float(run["auroc"]) for run in runs if run["dataset"] == row["dataset"])
        if not math.isclose(float(row["auroc"]), expected, abs_tol=1e-12):
            raise ValueError(f"Best-run table differs for {row['dataset']}")
    return {"archived_run_rows": len(runs), "unique_run_identities": len(set(identities)),
            "best_table_rows_checked": len(best), "status": "consistent",
            "limits": "Checks stored table consistency only, not raw predictions, training or unbiased model selection."}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
