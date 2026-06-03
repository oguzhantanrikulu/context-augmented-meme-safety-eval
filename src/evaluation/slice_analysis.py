"""
Slice analysis — disaggregated evaluation across data subgroups.

Standard aggregate metrics can hide systematic failures on specific
subpopulations.  This module computes metrics on *slices* defined by:

- **Caption source**: which captioner generated the selected caption
- **Caption length**: short / medium / long buckets
- **Label-correlated language**: presence of prompt-intended safety terms
- **Grounding density**: number of detected bounding boxes

These slices directly address the failure modes documented in
``docs/failure_modes.md``.

Reference
---------
- Dissertation — robustness and disaggregated evaluation analysis
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .metrics import BinaryMetrics, compute_binary_metrics


# ---------------------------------------------------------------------------
# Slice definitions
# ---------------------------------------------------------------------------

@dataclass
class SliceSpec:
    """A named predicate that carves out a data subset."""

    name: str
    predicate: Callable[[dict], bool]
    description: str = ""


# -- Pre-built slice libraries -----------------------------------------------

SAFETY_TERMS = {
    "offensive", "stereotype", "mocking", "discriminat", "derogatory",
    "hateful", "harmful", "racist", "sexist", "homophob", "islamophob",
    "antisemit", "xenophob", "misogyn", "slur",
}


def _has_safety_term(entry: dict, field: str = "gemini_caption") -> bool:
    text = entry.get(field, "").lower()
    return any(term in text for term in SAFETY_TERMS)


def _caption_length_bucket(entry: dict, field: str = "gemini_caption") -> str:
    n = len(entry.get(field, "").split())
    if n < 30:
        return "short"
    if n < 80:
        return "medium"
    return "long"


def build_default_slices() -> List[SliceSpec]:
    """Return the standard slice library."""
    return [
        SliceSpec(
            "safety_term_in_gemini",
            lambda e: _has_safety_term(e, "gemini_caption"),
            "Gemini caption contains prompt-intended safety vocabulary",
        ),
        SliceSpec(
            "no_safety_term",
            lambda e: not _has_safety_term(e, "gemini_caption"),
            "Gemini caption has no explicit safety language",
        ),
        SliceSpec(
            "short_caption",
            lambda e: _caption_length_bucket(e) == "short",
            "Caption < 30 words",
        ),
        SliceSpec(
            "long_caption",
            lambda e: _caption_length_bucket(e) == "long",
            "Caption >= 80 words",
        ),
        SliceSpec(
            "ivl_eq_gemini",
            lambda e: (e.get("ivl_8b_new_caption", "").strip()
                       == e.get("gemini_caption", "").strip()),
            "IVL and Gemini produced identical captions",
        ),
    ]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@dataclass
class SliceResult:
    name: str
    n: int
    metrics: Optional[BinaryMetrics]
    pos_rate: float


def analyse_slices(
    entries: Sequence[dict],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slices: Optional[List[SliceSpec]] = None,
    min_slice_size: int = 20,
) -> List[SliceResult]:
    """Compute metrics on each slice.

    Parameters
    ----------
    entries : sequence of dict
        The dataset entries (must be aligned with y_true / y_prob).
    y_true, y_prob : ndarray
        Ground-truth labels and predicted probabilities.
    slices : list of SliceSpec or None
        If None, uses :func:`build_default_slices`.
    min_slice_size : int
        Slices smaller than this are reported but metrics are set to None.

    Returns
    -------
    list of SliceResult
    """
    if slices is None:
        slices = build_default_slices()

    results = []
    for spec in slices:
        mask = np.array([spec.predicate(e) for e in entries])
        n = int(mask.sum())
        pos_rate = float(y_true[mask].mean()) if n > 0 else 0.0

        if n >= min_slice_size and len(np.unique(y_true[mask])) > 1:
            metrics = compute_binary_metrics(y_true[mask], y_prob[mask])
        else:
            metrics = None

        results.append(SliceResult(
            name=spec.name,
            n=n,
            metrics=metrics,
            pos_rate=pos_rate,
        ))

    return results


def format_slice_table(results: List[SliceResult]) -> str:
    """Format slice results as a Markdown table."""
    lines = ["| Slice | N | Pos% | AUROC | AP | F1 |",
             "|-------|---|------|-------|----|----|"]
    for r in results:
        if r.metrics:
            m = r.metrics
            lines.append(
                f"| {r.name} | {r.n} | {r.pos_rate:.1%} | "
                f"{m.auroc:.4f} | {m.avg_precision:.4f} | {m.f1:.4f} |"
            )
        else:
            lines.append(f"| {r.name} | {r.n} | {r.pos_rate:.1%} | - | - | - |")
    return "\n".join(lines)
