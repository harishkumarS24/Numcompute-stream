"""I/O utilities for streaming data loading.

Extends the original NumCompute io.py with:
- load_csv_with_header(): returns (data, header) tuple
- csv_chunk_iter(): generator that yields (X, y) chunks for streaming
- make_classification_csv(): synthetic data generator for demos

Only plain Python and NumPy are used.
"""

from __future__ import annotations

import os
from typing import Generator

import numpy as np


def load_csv(
    file_path: str,
    delimiter: str = ",",
    skip_header: int = 0,
    missing_value: float = np.nan,
    dtype=float,
) -> np.ndarray:
    """Load a delimited CSV file into a NumPy array.

    Parameters
    ----------
    file_path : str
    delimiter : str, default=','
    skip_header : int, default=0   -- rows to skip at the top
    missing_value : scalar, default=np.nan
    dtype : data-type, default=float

    Returns
    -------
    ndarray of shape (n_rows, n_cols)
    """
    if not isinstance(file_path, str):
        raise TypeError("file_path must be a string.")
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")
    return np.genfromtxt(
        file_path,
        delimiter=delimiter,
        skip_header=skip_header,
        filling_values=missing_value,
        dtype=dtype,
    )


def load_csv_with_header(
    file_path: str,
    delimiter: str = ",",
    label_col: int = -1,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a CSV file and return (X, y, header).

    The first row is assumed to be the header.

    Parameters
    ----------
    file_path : str
    delimiter : str, default=','
    label_col : int, default=-1
        Column index of the target label.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    header : list of str
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()
    header = header_line.split(delimiter)

    data = np.genfromtxt(
        file_path, delimiter=delimiter, skip_header=1,
        filling_values=np.nan, dtype=float,
    )

    if data.ndim == 1:
        data = data.reshape(1, -1)

    y = data[:, label_col].astype(int)
    X = np.delete(data, label_col, axis=1)
    feature_names = [h for i, h in enumerate(header) if i != (label_col % len(header))]

    return X, y, feature_names


def csv_chunk_iter(
    file_path: str,
    chunk_size: int = 100,
    delimiter: str = ",",
    label_col: int = -1,
    skip_header: bool = True,
) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
    """Yield (X_chunk, y_chunk) pairs from a CSV file row by row.

    Simulates a streaming data source by reading chunk_size rows at a time.

    Parameters
    ----------
    file_path : str
    chunk_size : int, default=100
    delimiter : str, default=','
    label_col : int, default=-1
    skip_header : bool, default=True

    Yields
    ------
    (X_chunk, y_chunk) : (ndarray, ndarray)
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        if skip_header:
            f.readline()

        buffer = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            buffer.append(line)
            if len(buffer) >= chunk_size:
                yield _parse_chunk(buffer, delimiter, label_col)
                buffer = []
        if buffer:
            yield _parse_chunk(buffer, delimiter, label_col)


def _parse_chunk(
    lines: list[str], delimiter: str, label_col: int
) -> tuple[np.ndarray, np.ndarray]:
    """Parse a list of CSV lines into (X, y)."""
    rows = []
    for line in lines:
        parts = line.split(delimiter)
        row = []
        for p in parts:
            p = p.strip()
            try:
                row.append(float(p))
            except ValueError:
                row.append(np.nan)
        rows.append(row)
    data = np.array(rows, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    y = data[:, label_col].astype(int)
    X = np.delete(data, label_col, axis=1)
    return X, y


def make_classification_csv(
    file_path: str,
    n_samples: int = 500,
    n_features: int = 4,
    n_classes: int = 3,
    noise: float = 0.1,
    random_state: int | None = 42,
) -> str:
    """Generate a synthetic classification CSV dataset and save to disk.

    Each class is drawn from a multivariate Gaussian cluster. The label is
    the last column.

    Parameters
    ----------
    file_path : str
    n_samples : int, default=500
    n_features : int, default=4
    n_classes : int, default=3
    noise : float, default=0.1   standard deviation of additive Gaussian noise
    random_state : int or None, default=42

    Returns
    -------
    file_path : str  (the saved path)
    """
    rng = np.random.RandomState(random_state)
    centres = rng.randn(n_classes, n_features) * 3.0
    per_class = n_samples // n_classes
    remainder = n_samples - per_class * n_classes

    X_parts, y_parts = [], []
    for c in range(n_classes):
        n_c = per_class + (1 if c < remainder else 0)
        X_c = centres[c] + rng.randn(n_c, n_features) + noise * rng.randn(n_c, n_features)
        X_parts.append(X_c)
        y_parts.append(np.full(n_c, c, dtype=int))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    # Shuffle
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    header = ",".join([f"feature_{i}" for i in range(n_features)] + ["label"])
    data = np.hstack([X, y.reshape(-1, 1)])

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for row in data:
            f.write(",".join(f"{v:.6f}" for v in row[:-1]) + f",{int(row[-1])}\n")

    return file_path
