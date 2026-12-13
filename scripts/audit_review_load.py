"""Recover the number of positive decisions from full-precision binary summaries.

This estimates queue size if every positive decision requires one human review.
It cannot recover example identities, ranking or recall after truncation.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "results/trained/per_experiment_metrics.csv"
SNAPSHOT = "52ec1d1c9743f4daa623d8b7e04ea99d08e8a9b328e8c8355a2035b1545985cc"


def implied_count(value: float, n: int) -> int:
    raw = value * n
    if not isfinite(value) or not 0 <= value <= 1 or abs(raw - round(raw)) > 1e-7:
        raise ValueError("Cannot infer an integer count at this precision")
    return round(raw)


def recover(row: dict[str, str]) -> tuple[int, int, int, int]:
    """Return TP, FP, FN, TN under ordinary unweighted binary metrics."""
    n = int(row["n_samples"])
    positives = implied_count(float(row["pos_rate"]), n)
    if not 0 < positives < n:
        raise ValueError("Expected both classes")
    tp = implied_count(float(row["recall@0.5"]), positives)
    tn = implied_count(float(row["acc@0.5"]), n) - tp
    fn = positives - tp
    fp = n - positives - tn
    if min(tp, fp, fn, tn) < 0 or tp + fp == 0:
        raise ValueError("Inconsistent counts or undefined precision")
    expected = {"prec@0.5": tp / (tp + fp), "f1@0.5": 2 * tp / (2 * tp + fp + fn)}
    for key, computed in expected.items():
        if not isclose(float(row[key]), computed, abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"Summary mismatch in {key}")
    return tp, fp, fn, tn


def audit(path: Path = SOURCE) -> dict:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SNAPSHOT:
        raise ValueError("Expected the archived 78-row summary at 9ce2a33")
    groups = defaultdict(list)
    seen = set()
    for row in csv.DictReader(raw.decode("utf-8").splitlines()):
        key = (row["dataset"], row["experiment"])
        if key in seen:
            raise ValueError("Duplicate run")
        seen.add(key)
        tp, fp, fn, tn = recover(row)
        group = (row["dataset"], tp + fp + fn + tn)
        groups[group].append((tp + fp, float(row["auroc"]), row["experiment"]))
    return dict(groups)


if __name__ == "__main__":
    total = over = 0
    for (dataset, n), entries in sorted(audit().items()):
        slots = n // 5
        flags = [e[0] for e in entries]
        count = sum(flagged > slots for flagged in flags)
        total += len(entries)
        over += count
        top = max(entries, key=lambda item: item[1])
        print(f"{dataset} n={n} cap={slots} over={count}/{len(entries)} "
              f"range={min(flags)}..{max(flags)} highest-AUROC flags={top[0]}")
    print(f"Runs exceeding floor(0.2 * n) at threshold 0.5: {over}/{total}")
