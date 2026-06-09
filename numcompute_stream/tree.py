"""Decision tree classifier with streaming (partial_fit) support.

Implements a CART-style decision tree using only NumPy. Supports:
- Standard batch fit() from scratch
- Incremental partial_fit() that rebuilds the tree on accumulated data
- Gini impurity and entropy split criteria
- Vectorised split evaluation across all features and thresholds
- NaN-safe operations throughout
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Internal node / leaf representation
# ---------------------------------------------------------------------------

class _Node:
    """A node in a binary decision tree."""

    __slots__ = (
        "feature_idx", "threshold", "left", "right",
        "value", "n_samples", "impurity",
    )

    def __init__(self):
        self.feature_idx: int | None = None
        self.threshold: float | None = None
        self.left: "_Node | None" = None
        self.right: "_Node | None" = None
        self.value: np.ndarray | None = None   # class probabilities at leaf
        self.n_samples: int = 0
        self.impurity: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


# ---------------------------------------------------------------------------
# Impurity helpers (vectorised)
# ---------------------------------------------------------------------------

def _gini(counts: np.ndarray) -> float:
    """Gini impurity from class counts array."""
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return float(1.0 - np.dot(p, p))


def _entropy(counts: np.ndarray) -> float:
    """Shannon entropy from class counts array."""
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    # numerically stable: ignore zero probabilities
    mask = p > 0
    return float(-np.dot(p[mask], np.log2(p[mask])))


def _impurity_fn(criterion: str):
    if criterion == "gini":
        return _gini
    if criterion == "entropy":
        return _entropy
    raise ValueError(f"criterion must be 'gini' or 'entropy', got '{criterion}'.")


# ---------------------------------------------------------------------------
# Best-split search (vectorised over thresholds, looped over features)
# ---------------------------------------------------------------------------

def _best_split(X: np.ndarray, y: np.ndarray, n_classes: int,
                criterion: str, max_features: int | None,
                min_samples_leaf: int) -> tuple[int, float, float]:
    """Return (best_feature_idx, best_threshold, best_gain).

    Returns (-1, nan, 0.0) when no beneficial split exists.
    """
    n_samples, n_features = X.shape
    impurity = _impurity_fn(criterion)

    total_counts = np.bincount(y, minlength=n_classes).astype(float)
    parent_impurity = impurity(total_counts)

    if parent_impurity == 0.0:
        return -1, np.nan, 0.0

    # Feature subsampling (used by random forests)
    rng_features = np.arange(n_features)
    if max_features is not None and max_features < n_features:
        rng_features = np.random.choice(n_features, size=max_features, replace=False)

    best_gain = 0.0
    best_feat = -1
    best_thresh = np.nan

    for feat in rng_features:
        col = X[:, feat]
        # skip if all NaN
        valid_mask = ~np.isnan(col)
        if valid_mask.sum() < 2 * min_samples_leaf:
            continue

        col_valid = col[valid_mask]
        y_valid = y[valid_mask]
        n_valid = len(y_valid)

        sorted_idx = np.argsort(col_valid, kind="stable")
        col_sorted = col_valid[sorted_idx]
        y_sorted = y_valid[sorted_idx]

        # Candidate thresholds: midpoints between distinct consecutive values
        unique_vals = np.unique(col_sorted)
        if len(unique_vals) < 2:
            continue
        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

        # Vectorised cumulative class counts for all threshold splits
        # Build one-hot matrix (n_valid x n_classes), then cumsum along rows
        onehot = np.zeros((n_valid, n_classes), dtype=np.float64)
        onehot[np.arange(n_valid), y_sorted] = 1.0
        cumcounts = np.cumsum(onehot, axis=0)  # (n_valid, n_classes)

        # For each threshold, find split point
        split_positions = np.searchsorted(col_sorted, thresholds, side="right")

        for thresh, pos in zip(thresholds, split_positions):
            if pos < min_samples_leaf or (n_valid - pos) < min_samples_leaf:
                continue
            left_counts = cumcounts[pos - 1]
            right_counts = total_counts - left_counts
            w_l = pos / n_samples
            w_r = (n_valid - pos) / n_samples
            gain = parent_impurity - w_l * impurity(left_counts) - w_r * impurity(right_counts)
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh

    return best_feat, best_thresh, best_gain


# ---------------------------------------------------------------------------
# Main DecisionTreeClassifier
# ---------------------------------------------------------------------------

class DecisionTreeClassifier:
    """CART Decision Tree Classifier.

    Parameters
    ----------
    criterion : {'gini', 'entropy'}, default='gini'
        Split quality measure.
    max_depth : int or None, default=None
        Maximum tree depth. None = grow until pure or min_samples_split.
    min_samples_split : int, default=2
        Minimum samples required to split a node.
    min_samples_leaf : int, default=1
        Minimum samples required in each leaf.
    max_features : int or None, default=None
        Number of features to consider at each split (for RF sub-sampling).

    Notes
    -----
    partial_fit() accumulates data and rebuilds the tree each call.
    This is a Hoeffding-tree inspired design but uses exact CART splits
    on the accumulated buffer — suitable for moderate-sized streams.
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
    ):
        _impurity_fn(criterion)   # validate early
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features

        self.root_: _Node | None = None
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.n_features_in_: int | None = None

        # Streaming buffer
        self._X_buf: np.ndarray | None = None
        self._y_buf: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Batch fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        """Fit the tree on (X, y) from scratch.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,) with integer class labels

        Returns
        -------
        self
        """
        X, y = self._validate_input(X, y, reset=True)
        self.root_ = self._build(X, y, depth=0)
        return self

    # ------------------------------------------------------------------
    # Streaming partial_fit
    # ------------------------------------------------------------------

    def partial_fit(
        self, X: np.ndarray, y: np.ndarray, classes: np.ndarray | None = None
    ) -> "DecisionTreeClassifier":
        """Incrementally update the tree by accumulating data.

        On the first call, behaves like fit(). On subsequent calls the new
        chunk is appended to the internal buffer and the tree is rebuilt.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)
        classes : array-like of shape (n_classes,), optional
            All possible class labels. Required on the first call if y does
            not contain all classes.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        if X.ndim != 2:
            raise ValueError("X must be 2D.")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with same length as X.")

        if self._X_buf is None:
            # First chunk
            if classes is not None:
                self.classes_ = np.sort(np.unique(np.asarray(classes, dtype=int)))
            else:
                self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
            self.n_features_in_ = X.shape[1]
            self._X_buf = X.copy()
            self._y_buf = y.copy()
        else:
            if X.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {X.shape[1]} features; expected {self.n_features_in_}."
                )
            self._X_buf = np.vstack([self._X_buf, X])
            self._y_buf = np.concatenate([self._y_buf, y])

        # Rebuild on full buffer
        y_mapped = self._map_labels(self._y_buf)
        self.root_ = self._build(self._X_buf, y_mapped, depth=0)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels for X."""
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities for X.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
        """
        if self.root_ is None:
            raise RuntimeError("Call fit() or partial_fit() before predict().")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2D.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features; expected {self.n_features_in_}."
            )
        return np.vstack([self._predict_single(self.root_, row) for row in X])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_input(self, X, y, reset: bool):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2:
            raise ValueError("X must be 2D.")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with same length as X.")
        if reset:
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
            self.n_features_in_ = X.shape[1]
            self._X_buf = None
            self._y_buf = None
        return X, self._map_labels(y)

    def _map_labels(self, y: np.ndarray) -> np.ndarray:
        """Map original class labels to 0..n_classes-1."""
        mapping = {c: i for i, c in enumerate(self.classes_)}
        return np.array([mapping.get(v, 0) for v in y], dtype=int)

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        node = _Node()
        node.n_samples = len(y)
        counts = np.bincount(y, minlength=self.n_classes_).astype(float)
        node.value = counts / counts.sum()
        node.impurity = _impurity_fn(self.criterion)(counts)

        # Stopping conditions
        stop = (
            node.impurity == 0.0
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        if stop:
            return node

        feat, thresh, gain = _best_split(
            X, y, self.n_classes_, self.criterion,
            self.max_features, self.min_samples_leaf,
        )

        if feat == -1 or gain <= 0.0:
            return node

        col = X[:, feat]
        nan_mask = np.isnan(col)
        left_mask = (~nan_mask) & (col <= thresh)
        right_mask = (~nan_mask) & (col > thresh)
        # NaN samples go to the larger child
        if nan_mask.any():
            if left_mask.sum() >= right_mask.sum():
                left_mask |= nan_mask
            else:
                right_mask |= nan_mask

        node.feature_idx = feat
        node.threshold = thresh
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    def _predict_single(self, node: _Node, x: np.ndarray) -> np.ndarray:
        if node.is_leaf:
            return node.value
        feat_val = x[node.feature_idx]
        if np.isnan(feat_val):
            # route NaN to child with more samples
            if node.left.n_samples >= node.right.n_samples:
                return self._predict_single(node.left, x)
            return self._predict_single(node.right, x)
        if feat_val <= node.threshold:
            return self._predict_single(node.left, x)
        return self._predict_single(node.right, x)

    def get_depth(self) -> int:
        """Return depth of the fitted tree."""
        def _depth(node):
            if node is None or node.is_leaf:
                return 0
            return 1 + max(_depth(node.left), _depth(node.right))
        return _depth(self.root_)

    def get_n_leaves(self) -> int:
        """Return number of leaf nodes."""
        def _leaves(node):
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return _leaves(node.left) + _leaves(node.right)
        return _leaves(self.root_)
