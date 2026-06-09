"""Random Forest ensemble classifier with streaming support.

Implements a bootstrap-aggregated ensemble of DecisionTreeClassifier
instances. Supports partial_fit() for incremental learning on data chunks.

Only NumPy is used; no external ML libraries.
"""

from __future__ import annotations

import numpy as np

from .tree import DecisionTreeClassifier


class RandomForestClassifier:
    """Random Forest classifier using bootstrap aggregation.

    Parameters
    ----------
    n_estimators : int, default=10
        Number of trees in the forest.
    criterion : {'gini', 'entropy'}, default='gini'
    max_depth : int or None, default=None
    min_samples_split : int, default=2
    min_samples_leaf : int, default=1
    max_features : int, str, or None, default='sqrt'
        'sqrt'  -> int(sqrt(n_features))
        'log2'  -> int(log2(n_features))
        int     -> exact count
        None    -> all features
    bootstrap : bool, default=True
        Whether to use bootstrap sampling.
    random_state : int or None, default=None

    Notes
    -----
    partial_fit() accumulates all seen data and rebuilds the forest.
    Each tree trains on a bootstrap sample of the accumulated buffer.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.estimators_: list[DecisionTreeClassifier] = []
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.n_features_in_: int | None = None

        # Streaming buffer
        self._X_buf: np.ndarray | None = None
        self._y_buf: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Batch fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        """Fit the forest from scratch on (X, y).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self._validate_shapes(X, y)

        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        # Reset buffer on full re-fit
        self._X_buf = X.copy()
        self._y_buf = y.copy()

        self._build_forest(X, y)
        return self

    # ------------------------------------------------------------------
    # Streaming partial_fit
    # ------------------------------------------------------------------

    def partial_fit(
        self, X: np.ndarray, y: np.ndarray, classes: np.ndarray | None = None
    ) -> "RandomForestClassifier":
        """Incrementally update the forest by accumulating data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)
        classes : array-like, optional
            All possible class labels. Required on the first call.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self._validate_shapes(X, y)

        if self._X_buf is None:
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

        self._build_forest(self._X_buf, self._y_buf)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return majority-vote class labels for X."""
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return averaged class probabilities across all trees.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
        """
        if not self.estimators_:
            raise RuntimeError("Call fit() or partial_fit() before predict().")
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features; expected {self.n_features_in_}."
            )
        all_probas = np.array([tree.predict_proba(X) for tree in self.estimators_])
        return np.mean(all_probas, axis=0)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_shapes(self, X: np.ndarray, y: np.ndarray):
        if X.ndim != 2:
            raise ValueError("X must be 2D.")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with same length as X.")
        if len(X) == 0:
            raise ValueError("X must not be empty.")

    def _resolve_max_features(self, n_features: int) -> int | None:
        mf = self.max_features
        if mf is None:
            return None
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, (int, np.integer)):
            return max(1, min(int(mf), n_features))
        raise ValueError(f"max_features must be 'sqrt', 'log2', int, or None; got {mf!r}.")

    def _build_forest(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        max_features = self._resolve_max_features(n_features)

        self.estimators_ = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
            )
            if self.bootstrap:
                idx = rng.randint(0, n_samples, size=n_samples)
                tree.fit(X[idx], y[idx])
            else:
                tree.fit(X, y)
            self.estimators_.append(tree)
