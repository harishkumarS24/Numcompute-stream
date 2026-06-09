"""Streaming pipeline: chain transformers and a final estimator.

StreamingPipeline extends the original Pipeline concept with:
- partial_fit(X, y)  -- incremental update of transformers + estimator
- Logging of per-chunk metrics (accuracy) during streaming

Only NumPy is used.
"""

from __future__ import annotations

import numpy as np


class StreamingPipeline:
    """Chain of transformers followed by a streaming-compatible estimator.

    Parameters
    ----------
    steps : list of (name, object) pairs
        All intermediate steps must implement fit() and transform().
        Transformers that support partial_fit() will be updated
        incrementally; others are re-fit on the transformed chunk.
        The final step must implement fit() (or partial_fit()) and predict().

    Attributes
    ----------
    chunk_log_ : list of dict
        Per-chunk log entries recorded during partial_fit().

    Examples
    --------
    >>> from numcompute_stream.preprocessing import StreamingStandardScaler
    >>> from numcompute_stream.tree import DecisionTreeClassifier
    >>> pipe = StreamingPipeline([
    ...     ("scaler", StreamingStandardScaler()),
    ...     ("clf",    DecisionTreeClassifier(max_depth=4)),
    ... ])
    >>> for X_chunk, y_chunk in chunks:
    ...     pipe.partial_fit(X_chunk, y_chunk)
    >>> pipe.predict(X_test)
    """

    def __init__(self, steps: list):
        if not steps:
            raise ValueError("steps must be a non-empty list.")
        for item in steps:
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                raise ValueError("Each step must be a (name, object) pair.")
            name, obj = item
            if not isinstance(name, str) or not name:
                raise ValueError("Step name must be a non-empty string.")
            if not hasattr(obj, "fit"):
                raise ValueError(f"Step '{name}' must implement fit().")
        self.steps = list(steps)
        self.chunk_log_: list[dict] = []

    # ------------------------------------------------------------------
    # Batch fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "StreamingPipeline":
        """Fit the full pipeline in batch mode.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,), optional

        Returns
        -------
        self
        """
        Xt = np.asarray(X, dtype=float)
        for name, step in self.steps[:-1]:
            if not hasattr(step, "transform"):
                raise ValueError(f"Intermediate step '{name}' must implement transform().")
            Xt = self._fit_transform(step, Xt, y)
        last_name, last_step = self.steps[-1]
        self._fit_step(last_step, Xt, y)
        return self

    # ------------------------------------------------------------------
    # Streaming partial_fit
    # ------------------------------------------------------------------

    def partial_fit(
        self, X: np.ndarray, y: np.ndarray = None, classes: np.ndarray | None = None
    ) -> "StreamingPipeline":
        """Incrementally update each step in the pipeline.

        Transformers that implement partial_fit() are updated incrementally.
        Others are re-fit on each chunk (stateless or batch-only transformers).
        The final estimator must implement partial_fit() or fit().

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)
        classes : array-like, optional
            Passed to the final estimator's partial_fit() if accepted.

        Returns
        -------
        self
        """
        Xt = np.asarray(X, dtype=float)

        # Update all intermediate transformers
        for name, step in self.steps[:-1]:
            if not hasattr(step, "transform"):
                raise ValueError(f"Intermediate step '{name}' must implement transform().")
            if hasattr(step, "partial_fit"):
                step.partial_fit(Xt)
            else:
                self._fit_step(step, Xt, y)
            Xt = step.transform(Xt)

        # Update final estimator
        last_name, last_step = self.steps[-1]
        if hasattr(last_step, "partial_fit"):
            try:
                last_step.partial_fit(Xt, y, classes=classes)
            except TypeError:
                last_step.partial_fit(Xt, y)
        else:
            self._fit_step(last_step, Xt, y)

        # Log metrics if estimator can predict
        if y is not None and hasattr(last_step, "predict"):
            try:
                y_pred = last_step.predict(Xt)
                acc = float(np.mean(y_pred == np.asarray(y)))
                self.chunk_log_.append({
                    "chunk": len(self.chunk_log_),
                    "n_samples": len(y),
                    "accuracy": acc,
                })
            except Exception:
                pass

        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Apply transformers then predict with the final estimator.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
        """
        Xt = np.asarray(X, dtype=float)
        for name, step in self.steps[:-1]:
            if not hasattr(step, "transform"):
                raise ValueError(f"Step '{name}' must implement transform().")
            Xt = step.transform(Xt)
        last_name, last_step = self.steps[-1]
        if not hasattr(last_step, "predict"):
            raise ValueError(f"Final step '{last_name}' must implement predict().")
        return last_step.predict(Xt)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Apply transformers then predict_proba with the final estimator."""
        Xt = np.asarray(X, dtype=float)
        for name, step in self.steps[:-1]:
            Xt = step.transform(Xt)
        last_name, last_step = self.steps[-1]
        if not hasattr(last_step, "predict_proba"):
            raise ValueError(f"Final step '{last_name}' must implement predict_proba().")
        return last_step.predict_proba(Xt)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy of the pipeline on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_step(step, X, y=None):
        try:
            step.fit(X, y)
        except TypeError:
            step.fit(X)

    @staticmethod
    def _fit_transform(step, X, y=None):
        if hasattr(step, "fit_transform"):
            try:
                return step.fit_transform(X, y)
            except TypeError:
                return step.fit_transform(X)
        StreamingPipeline._fit_step(step, X, y)
        return step.transform(X)

    @property
    def named_steps(self) -> dict:
        return dict(self.steps)
