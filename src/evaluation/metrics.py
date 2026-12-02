"""
Evaluation metrics for binary meme-safety classification.

Provides the standard metric suite used across all experiments:
AUROC, Average Precision, Accuracy, F1, Precision, Recall.
Threshold calibration is separate from held-out evaluation. No training loop
or focal-loss implementation is included in this module.

Reference
---------
- TRACE paper, Section 3.3 — Experimental Setup
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class BinaryMetrics:
    """Container for binary classification metrics."""

    auroc: Optional[float]
    avg_precision: float
    accuracy: float
    f1: float
    precision: float
    recall: float
    threshold: float = 0.5
    n_samples: int = 0
    pos_rate: float = 0.0

    def to_dict(self) -> dict:
        # Preserve the exact decision threshold for replay. Round only display text.
        return dict(self.__dict__)

    def summary(self) -> str:
        auc = "undefined" if self.auroc is None else f"{self.auroc:.4f}"
        return (
            f"AUROC={auc}  AP={self.avg_precision:.4f}  "
            f"F1={self.f1:.4f}  Acc={self.accuracy:.4f}  "
            f"(n={self.n_samples}, pos={self.pos_rate:.1%}, thr={self.threshold:.3f})"
        )


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute the full metric suite.

    Parameters
    ----------
    y_true : ndarray of int
        Ground-truth labels (0 or 1).
    y_prob : ndarray of float
        Predicted probabilities for class 1.
    threshold : float
        Fixed threshold, or a value selected separately on calibration data.
        None is rejected: evaluating labels must never implicitly tune them.

    Returns
    -------
    BinaryMetrics
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true, y_prob = validate_binary_inputs(y_true, y_prob)
    if threshold is None or not np.isscalar(threshold) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number in [0, 1], fixed before evaluation")

    y_pred = (y_prob >= threshold).astype(int)

    return BinaryMetrics(
        auroc=float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        avg_precision=float(average_precision_score(y_true, y_prob)) if y_true.any() else 0.0,
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        threshold=threshold,
        n_samples=len(y_true),
        pos_rate=float(y_true.mean()),
    )


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select positive-class F1 threshold on *calibration* data only.

    Both classes must be present. Reuse the returned value unchanged on test
    and every test subgroup; never report this calibration optimum as test F1.
    """
    from sklearn.metrics import precision_recall_curve
    y_true, y_prob = validate_binary_inputs(y_true, y_prob)
    if len(np.unique(y_true)) != 2:
        raise ValueError("Calibration requires both negative and positive examples")
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-10)
    return float(thresholds[np.argmax(f1)])


def validate_binary_inputs(y_true, y_prob):
    truth = np.asarray(y_true)
    probability = np.asarray(y_prob, dtype=float)
    if truth.ndim != 1 or probability.ndim != 1 or truth.shape != probability.shape or not truth.size:
        raise ValueError("Labels and scores must be nonempty aligned one-dimensional arrays")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("Labels must be binary 0/1 values")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Scores must be finite probabilities in [0, 1]")
    return truth.astype(int), probability
