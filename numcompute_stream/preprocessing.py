"""Streaming-compatible preprocessing transformers.

Each transformer supports:
- fit(X)          -- batch fit from scratch
- transform(X)    -- apply learned parameters
- fit_transform(X)
- partial_fit(X)  -- incremental Welford-based update (StandardScaler)
                     or min/max update (MinMaxScaler)

Uses only NumPy; no Python loops in hot paths.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _to2d(X, dtype=float, name="X") -> np.ndarray:
    arr = np.asarray(X, dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got {arr.ndim}D.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must have at least one sample.")
    return arr


def _check_n_features(X: np.ndarray, n_features_in_: int, name="X"):
    if X.shape[1] != n_features_in_:
        raise ValueError(
            f"{name} has {X.shape[1]} features; transformer was fitted with {n_features_in_}."
        )


# ---------------------------------------------------------------------------
# StandardScaler with Welford streaming update
# ---------------------------------------------------------------------------

class StreamingStandardScaler:
    """Standardise features online using Welford's incremental algorithm.

    Maintains running mean and variance so each partial_fit() call is O(n)
    in the size of the new chunk, not the full history.

    Parameters
    ----------
    copy : bool, default=True
        Whether to copy X before transforming.
    """

    def __init__(self, copy: bool = True):
        self.copy = copy
        self.mean_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.n_samples_seen_: int = 0
        self.n_features_in_: int | None = None

    # Welford batch update
    def _welford_update(self, X: np.ndarray):
        """Update running mean/variance with a new batch X (no NaN assumed here)."""
        n_new = X.shape[0]
        new_mean = np.nanmean(X, axis=0)
        new_var = np.nanvar(X, axis=0)

        if self.n_samples_seen_ == 0:
            self.mean_ = new_mean.copy()
            self.var_ = new_var.copy()
            self.n_samples_seen_ = n_new
            return

        n_old = self.n_samples_seen_
        n_total = n_old + n_new
        delta = new_mean - self.mean_
        combined_mean = self.mean_ + delta * n_new / n_total
        combined_var = (
            (self.var_ * n_old + new_var * n_new + delta ** 2 * n_old * n_new / n_total)
            / n_total
        )
        self.mean_ = combined_mean
        self.var_ = combined_var
        self.n_samples_seen_ = n_total

    @property
    def std_(self) -> np.ndarray | None:
        if self.var_ is None:
            return None
        std = np.sqrt(self.var_)
        return np.where((std == 0) | np.isnan(std), 1.0, std)

    def fit(self, X) -> "StreamingStandardScaler":
        """Fit from scratch (resets streaming state)."""
        X = _to2d(X)
        self.n_samples_seen_ = 0
        self.mean_ = None
        self.var_ = None
        self.n_features_in_ = X.shape[1]
        self._welford_update(X)
        return self

    def partial_fit(self, X) -> "StreamingStandardScaler":
        """Incrementally update statistics with a new chunk."""
        X = _to2d(X)
        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
        else:
            _check_n_features(X, self.n_features_in_)
        self._welford_update(X)
        return self

    def transform(self, X) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Call fit() or partial_fit() before transform().")
        X = _to2d(X)
        _check_n_features(X, self.n_features_in_)
        if self.copy:
            X = X.copy()
        return (X - self.mean_) / self.std_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# MinMaxScaler with streaming min/max tracking
# ---------------------------------------------------------------------------

class StreamingMinMaxScaler:
    """Scale features to [0, 1] with online min/max tracking.

    partial_fit() updates running min/max with each new chunk.
    """

    def __init__(self, feature_range: tuple = (0.0, 1.0)):
        lo, hi = feature_range
        if lo >= hi:
            raise ValueError("feature_range must satisfy min < max.")
        self.feature_range = (float(lo), float(hi))
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X) -> "StreamingMinMaxScaler":
        X = _to2d(X)
        self.n_features_in_ = X.shape[1]
        self.data_min_ = np.nanmin(X, axis=0)
        self.data_max_ = np.nanmax(X, axis=0)
        return self

    def partial_fit(self, X) -> "StreamingMinMaxScaler":
        X = _to2d(X)
        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
            self.data_min_ = np.nanmin(X, axis=0)
            self.data_max_ = np.nanmax(X, axis=0)
        else:
            _check_n_features(X, self.n_features_in_)
            self.data_min_ = np.minimum(self.data_min_, np.nanmin(X, axis=0))
            self.data_max_ = np.maximum(self.data_max_, np.nanmax(X, axis=0))
        return self

    def transform(self, X) -> np.ndarray:
        if self.data_min_ is None:
            raise RuntimeError("Call fit() or partial_fit() before transform().")
        X = _to2d(X)
        _check_n_features(X, self.n_features_in_)
        lo, hi = self.feature_range
        rng = self.data_max_ - self.data_min_
        rng = np.where(rng == 0, 1.0, rng)
        X_std = (X - self.data_min_) / rng
        return X_std * (hi - lo) + lo

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# SimpleImputer with streaming mode
# ---------------------------------------------------------------------------

class StreamingImputer:
    """Replace NaN values column-wise with running statistics.

    Supports strategies: 'mean', 'median', 'constant'.
    partial_fit() updates running mean (for 'mean' strategy) incrementally.
    For 'median', the full buffer is required; partial_fit re-estimates from
    seen samples (approximate streaming median).
    """

    def __init__(self, strategy: str = "mean", fill_value: float = 0.0):
        if strategy not in {"mean", "median", "constant"}:
            raise ValueError("strategy must be 'mean', 'median', or 'constant'.")
        self.strategy = strategy
        self.fill_value = float(fill_value)
        self.statistics_: np.ndarray | None = None
        self.n_features_in_: int | None = None

        # For streaming mean
        self._n_seen: np.ndarray | None = None
        self._running_sum: np.ndarray | None = None
        # For streaming median (store compact buffer, capped at 10k rows)
        self._median_buf: np.ndarray | None = None
        self._median_cap = 10_000

    def fit(self, X) -> "StreamingImputer":
        X = _to2d(X)
        self.n_features_in_ = X.shape[1]
        self._init_streaming(X)
        self._update_streaming(X)
        self.statistics_ = self._compute_statistics()
        return self

    def partial_fit(self, X) -> "StreamingImputer":
        X = _to2d(X)
        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
            self._init_streaming(X)
        else:
            _check_n_features(X, self.n_features_in_)
        self._update_streaming(X)
        self.statistics_ = self._compute_statistics()
        return self

    def transform(self, X) -> np.ndarray:
        if self.statistics_ is None:
            raise RuntimeError("Call fit() or partial_fit() before transform().")
        X = _to2d(X)
        _check_n_features(X, self.n_features_in_)
        return np.where(np.isnan(X), self.statistics_, X)

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def _init_streaming(self, X: np.ndarray):
        n = X.shape[1]
        if self.strategy == "mean":
            self._n_seen = np.zeros(n, dtype=float)
            self._running_sum = np.zeros(n, dtype=float)
        elif self.strategy == "median":
            self._median_buf = None

    def _update_streaming(self, X: np.ndarray):
        if self.strategy == "mean":
            valid = ~np.isnan(X)
            self._n_seen += valid.sum(axis=0)
            X_filled = np.where(np.isnan(X), 0.0, X)
            self._running_sum += X_filled.sum(axis=0)
        elif self.strategy == "median":
            if self._median_buf is None:
                self._median_buf = X[:self._median_cap]
            else:
                combined = np.vstack([self._median_buf, X])
                self._median_buf = combined[-self._median_cap:]

    def _compute_statistics(self) -> np.ndarray:
        if self.strategy == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                stats = np.where(
                    self._n_seen > 0,
                    self._running_sum / self._n_seen,
                    self.fill_value,
                )
            return np.where(np.isnan(stats), self.fill_value, stats)
        if self.strategy == "median":
            if self._median_buf is None:
                return np.full(self.n_features_in_, self.fill_value)
            stats = np.nanmedian(self._median_buf, axis=0)
            return np.where(np.isnan(stats), self.fill_value, stats)
        return np.full(self.n_features_in_, self.fill_value)
