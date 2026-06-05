"""
Evaluation metrics for binary meme-safety classification.

Provides the standard metric suite used across all experiments:
AUROC, Average Precision, Accuracy, F1, Precision, Recall.
Also includes the optimal-threshold search and focal loss from the
training pipeline.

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

    auroc: float
    avg_precision: float
    accuracy: float
    f1: float
    precision: float
    recall: float
    threshold: float = 0.5
    n_samples: int = 0
    pos_rate: float = 0.0

    def to_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}

    def summary(self) -> str:
        return (
            f"AUROC={self.auroc:.4f}  AP={self.avg_precision:.4f}  "
            f"F1={self.f1:.4f}  Acc={self.accuracy:.4f}  "
            f"(n={self.n_samples}, pos={self.pos_rate:.1%}, thr={self.threshold:.3f})"
        )


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None,
) -> BinaryMetrics:
    """Compute the full metric suite.

    Parameters
    ----------
    y_true : ndarray of int
        Ground-truth labels (0 or 1).
    y_prob : ndarray of float
        Predicted probabilities for class 1.
    threshold : float or None
        Decision threshold.  If None, the optimal threshold (max F1 on
        the precision-recall curve) is selected automatically.

    Returns
    -------
    BinaryMetrics
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    # Optimal threshold via precision-recall curve
    if threshold is None:
        if len(np.unique(y_true)) > 1:
            prec_arr, rec_arr, thr_arr = precision_recall_curve(y_true, y_prob)
            # sklearn returns one more precision/recall point than thresholds.
            # Threshold t_i corresponds to precision/recall at index i, not the
            # final sentinel point with recall=0.
            f1_arr = 2 * prec_arr[:-1] * rec_arr[:-1] / (prec_arr[:-1] + rec_arr[:-1] + 1e-10)
            threshold = float(thr_arr[np.argmax(f1_arr)])
        else:
            threshold = 0.5

    y_pred = (y_prob >= threshold).astype(int)

    return BinaryMetrics(
        auroc=float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        avg_precision=float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        threshold=threshold,
        n_samples=len(y_true),
        pos_rate=float(y_true.mean()),
    )


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the threshold that maximises F1."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-10)
    return float(thresholds[np.argmax(f1)])
