"""Measure distinct incident coverage at a fixed number of review slots.

Ranking can use predicted clusters. Only evaluation sees verified incident IDs.
This snapshot has neither timestamps nor a service model, so it cannot measure
wall-clock delay. An incident's first review rank is a one-based queue position.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Alert:
    uid: str
    score: float
    predicted_group: str | None = None


def order_alerts(alerts: Iterable[Alert], *, diversify: bool = False) -> list[str]:
    """Break ties by stable ID. Optionally defer repeats until each group appears."""
    rows = list(alerts)
    ids = set()
    for row in rows:
        if not isinstance(row.uid, str) or not row.uid.strip() or row.uid in ids:
            raise ValueError("Alert IDs must be unique nonempty strings")
        ids.add(row.uid)
        if not isfinite(row.score):
            raise ValueError("Invalid score")
        group = row.predicted_group
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError("Provide a nonempty cluster label or None")
    seen = set()
    first, repeats = [], []
    for row in sorted(rows, key=lambda x: (-x.score, x.uid)):
        group = row.predicted_group
        if diversify and group is not None and group in seen:
            repeats.append(row.uid)
        else:
            first.append(row.uid)
            if group is not None:
                seen.add(group)
    return first + repeats


def audit_queue(order: Sequence[str], truth: Mapping[str, str | None], budget: int) -> dict:
    """A None label means a verified non-incident. Missing labels are an error."""
    if type(budget) is not int or not 0 <= budget <= len(order):
        raise ValueError("Budget must be a whole number of available review slots")
    if len(set(order)) != len(order) or set(order) != set(truth):
        raise ValueError("Order must contain every labelled ID exactly once")
    hits, first_rank = 0, {}
    for rank, key in enumerate(order, start=1):
        event = truth[key]
        if event is None:
            continue
        if not isinstance(event, str) or not event.strip():
            raise ValueError("Invalid incident label")
        first_rank.setdefault(event, rank)
        hits += int(rank <= budget)
    covered = sum(rank <= budget for rank in first_rank.values())
    return dict(slots=budget, relevant_alerts=hits, unique_incidents=covered,
                repeats=hits-covered, irrelevant=budget-hits,
                incident_recall=covered/len(first_rank) if first_rank else None,
                first_rank=first_rank)
