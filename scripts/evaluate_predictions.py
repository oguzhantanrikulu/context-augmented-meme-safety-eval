"""Evaluate saved probabilities without tuning on held-out test labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_binary_metrics, find_best_threshold
from src.utils.hashing import atomic_write_json


def load_scores(path: Path, id_column="id", label_column="label", score_column="score"):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {id_column, label_column, score_column}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing ID, label or score column")
        rows = list(reader)
    identifiers = [row[id_column].strip() for row in rows]
    if not rows or any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{path.name}: IDs must be nonempty and unique")
    labels = [float(row[label_column]) for row in rows]
    scores = [float(row[score_column]) for row in rows]
    # Validation occurs before any threshold selection or output write.
    compute_binary_metrics(labels, scores, threshold=0.5)
    return identifiers, labels, scores


def evaluate_files(test_csv, calibration_csv=None, threshold=0.5, **columns):
    identifiers, labels, scores = load_scores(test_csv, **columns)
    protocol = {"threshold_source": "fixed", "threshold_metric": None,
                "test_sha256": hashlib.sha256(test_csv.read_bytes()).hexdigest()}
    if calibration_csv:
        calibration_ids, calibration_labels, calibration_scores = load_scores(calibration_csv, **columns)
        if set(identifiers) & set(calibration_ids):
            raise ValueError("Calibration and test IDs overlap; use disjoint splits")
        threshold = find_best_threshold(calibration_labels, calibration_scores)
        protocol.update(threshold_source="calibration", threshold_metric="positive_class_f1",
                        calibration_n=len(calibration_ids),
                        calibration_sha256=hashlib.sha256(calibration_csv.read_bytes()).hexdigest())
    return {"protocol": protocol, "metrics": compute_binary_metrics(labels, scores, threshold).to_dict(),
            "limits": "ID-disjointness does not establish family/document independence. Audit split provenance separately."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_csv", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--calibration-csv", type=Path)
    selection.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.is_relative_to(ROOT / "results") or destination.exists():
        parser.error("Choose a new output file outside the versioned results/ directory")
    try:
        result = evaluate_files(args.test_csv, args.calibration_csv, args.threshold,
                                id_column=args.id_column, label_column=args.label_column,
                                score_column=args.score_column)
    except ValueError as exc:
        parser.error(str(exc))
    atomic_write_json(destination, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
