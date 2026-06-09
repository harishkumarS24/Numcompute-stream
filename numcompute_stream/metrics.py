"""Streaming evaluation metrics.

All metrics support both single-batch and incremental (streaming) evaluation.
StreamingMetrics.update() accumulates predictions and labels chunk by chunk,
then computes accuracy, precision, recall, F1, and confusion matrix on demand.

Only NumPy is used.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Stateless helpers (vectorised)
# ---------------------------------------------------------------------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correct predictions.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float in [0, 1]
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty.")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray | None = None
) -> np.ndarray:
    """Compute confusion matrix C where C[i, j] = count(true=i, pred=j).

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
    classes : array-like, optional
        Ordered class labels. Inferred from data if None.

    Returns
    -------
    C : ndarray of shape (n_classes, n_classes)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if classes is None:
        classes = np.unique(np.concatenate([y_true, y_pred]))
    classes = np.asarray(classes)
    n = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    C = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            C[idx[t], idx[p]] += 1
    return C


def _per_class_stats(C: np.ndarray):
    """Return TP, FP, FN arrays from confusion matrix."""
    TP = np.diag(C).astype(float)
    FP = C.sum(axis=0) - TP
    FN = C.sum(axis=1) - TP
    return TP, FP, FN


def precision_score(
    y_true: np.ndarray, y_pred: np.ndarray,
    average: str = "macro", classes: np.ndarray | None = None
) -> float:
    """Precision with macro or weighted averaging.

    Parameters
    ----------
    average : {'macro', 'weighted', 'micro'}
    """
    C = confusion_matrix(y_true, y_pred, classes)
    TP, FP, _ = _per_class_stats(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where(TP + FP > 0, TP / (TP + FP), 0.0)
    if average == "micro":
        return float(TP.sum() / (TP.sum() + FP.sum())) if (TP.sum() + FP.sum()) > 0 else 0.0
    if average == "weighted":
        support = C.sum(axis=1).astype(float)
        total = support.sum()
        return float(np.dot(per_class, support) / total) if total > 0 else 0.0
    return float(np.mean(per_class))   # macro


def recall_score(
    y_true: np.ndarray, y_pred: np.ndarray,
    average: str = "macro", classes: np.ndarray | None = None
) -> float:
    """Recall with macro or weighted averaging."""
    C = confusion_matrix(y_true, y_pred, classes)
    TP, _, FN = _per_class_stats(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where(TP + FN > 0, TP / (TP + FN), 0.0)
    if average == "micro":
        return float(TP.sum() / (TP.sum() + FN.sum())) if (TP.sum() + FN.sum()) > 0 else 0.0
    if average == "weighted":
        support = C.sum(axis=1).astype(float)
        total = support.sum()
        return float(np.dot(per_class, support) / total) if total > 0 else 0.0
    return float(np.mean(per_class))


def f1_score(
    y_true: np.ndarray, y_pred: np.ndarray,
    average: str = "macro", classes: np.ndarray | None = None
) -> float:
    """F1 score with macro or weighted averaging."""
    C = confusion_matrix(y_true, y_pred, classes)
    TP, FP, FN = _per_class_stats(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 2 * TP + FP + FN
        per_class = np.where(denom > 0, 2 * TP / denom, 0.0)
    if average == "micro":
        d = 2 * TP.sum() + FP.sum() + FN.sum()
        return float(2 * TP.sum() / d) if d > 0 else 0.0
    if average == "weighted":
        support = C.sum(axis=1).astype(float)
        total = support.sum()
        return float(np.dot(per_class, support) / total) if total > 0 else 0.0
    return float(np.mean(per_class))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("Shape mismatch.")
    return float(np.mean((y_true - y_pred) ** 2))


# ---------------------------------------------------------------------------
# StreamingMetrics — incremental accumulation
# ---------------------------------------------------------------------------

class StreamingMetrics:
    """Accumulate predictions and ground truth over streaming chunks.

    Usage
    -----
    >>> sm = StreamingMetrics(classes=[0, 1, 2])
    >>> sm.update(y_true_chunk, y_pred_chunk)
    >>> print(sm.accuracy(), sm.f1())

    Methods
    -------
    update(y_true, y_pred)
        Accumulate a new batch.
    accuracy() -> float
    precision(average='macro') -> float
    recall(average='macro') -> float
    f1(average='macro') -> float
    confusion_matrix() -> ndarray
    reset()
        Clear all accumulated data.
    history() -> dict
        Per-chunk metric history for visualisation.
    """

    def __init__(self, classes: np.ndarray | None = None):
        self.classes_ = None if classes is None else np.sort(np.asarray(classes))
        self._C: np.ndarray | None = None          # running confusion matrix
        self._n_correct: int = 0
        self._n_total: int = 0
        self._chunk_history: list[dict] = []

    def update(self, y_true, y_pred) -> "StreamingMetrics":
        """Accumulate a new batch of true/predicted labels.

        Parameters
        ----------
        y_true, y_pred : array-like of shape (n_samples,)

        Returns
        -------
        self
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape.")

        # Determine classes
        if self.classes_ is None:
            self.classes_ = np.unique(np.concatenate([y_true, y_pred]))

        n = len(self.classes_)

        # Build incremental confusion matrix
        C_chunk = np.zeros((n, n), dtype=int)
        idx = {c: i for i, c in enumerate(self.classes_)}
        for t, p in zip(y_true, y_pred):
            if t in idx and p in idx:
                C_chunk[idx[t], idx[p]] += 1

        if self._C is None:
            self._C = C_chunk
        else:
            # Resize if new classes appeared (defensive)
            if C_chunk.shape != self._C.shape:
                new_C = np.zeros_like(C_chunk)
                s = self._C.shape[0]
                new_C[:s, :s] = self._C
                self._C = new_C
            self._C += C_chunk

        self._n_correct += int(np.sum(y_true == y_pred))
        self._n_total += len(y_true)

        # Record per-chunk history
        acc = int(np.sum(y_true == y_pred)) / len(y_true) if len(y_true) > 0 else 0.0
        TP = np.diag(C_chunk).astype(float)
        FP = C_chunk.sum(axis=0) - TP
        FN = C_chunk.sum(axis=1) - TP
        denom = 2 * TP + FP + FN
        per_f1 = np.where(denom > 0, 2 * TP / denom, 0.0)
        self._chunk_history.append({
            "n_samples": len(y_true),
            "accuracy": float(acc),
            "f1_macro": float(np.mean(per_f1)),
        })
        return self

    def accuracy(self) -> float:
        """Cumulative accuracy over all seen samples."""
        if self._n_total == 0:
            return 0.0
        return self._n_correct / self._n_total

    def confusion_matrix(self) -> np.ndarray:
        if self._C is None:
            raise RuntimeError("No data accumulated yet.")
        return self._C.copy()

    def precision(self, average: str = "macro") -> float:
        if self._C is None:
            return 0.0
        TP, FP, _ = _per_class_stats(self._C)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_class = np.where(TP + FP > 0, TP / (TP + FP), 0.0)
        if average == "weighted":
            support = self._C.sum(axis=1).astype(float)
            total = support.sum()
            return float(np.dot(per_class, support) / total) if total > 0 else 0.0
        return float(np.mean(per_class))

    def recall(self, average: str = "macro") -> float:
        if self._C is None:
            return 0.0
        TP, _, FN = _per_class_stats(self._C)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_class = np.where(TP + FN > 0, TP / (TP + FN), 0.0)
        if average == "weighted":
            support = self._C.sum(axis=1).astype(float)
            total = support.sum()
            return float(np.dot(per_class, support) / total) if total > 0 else 0.0
        return float(np.mean(per_class))

    def f1(self, average: str = "macro") -> float:
        if self._C is None:
            return 0.0
        TP, FP, FN = _per_class_stats(self._C)
        denom = 2 * TP + FP + FN
        per_class = np.where(denom > 0, 2 * TP / denom, 0.0)
        if average == "weighted":
            support = self._C.sum(axis=1).astype(float)
            total = support.sum()
            return float(np.dot(per_class, support) / total) if total > 0 else 0.0
        return float(np.mean(per_class))

    def history(self) -> dict:
        """Return per-chunk metric history as dict of lists."""
        if not self._chunk_history:
            return {"accuracy": [], "f1_macro": [], "n_samples": []}
        return {
            k: [d[k] for d in self._chunk_history]
            for k in self._chunk_history[0]
        }

    def reset(self) -> "StreamingMetrics":
        """Clear all accumulated state."""
        self._C = None
        self._n_correct = 0
        self._n_total = 0
        self._chunk_history = []
        return self
