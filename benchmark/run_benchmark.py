"""Benchmark: single DecisionTree vs RandomForest under streaming conditions.

Also benchmarks vectorised split evaluation vs a naive Python loop baseline.

Run with:  python benchmark/run_benchmark.py
"""

import sys
import os
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.ensemble import RandomForestClassifier
from numcompute_stream.io import make_classification_csv, csv_chunk_iter
from numcompute_stream.metrics import accuracy


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

def _timeit(fn, n_runs: int = 3):
    times = []
    result = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return result, np.mean(times), np.std(times)


# ---------------------------------------------------------------------------
# Naive loop-based split search (baseline)
# ---------------------------------------------------------------------------

def _naive_best_split(X: np.ndarray, y: np.ndarray):
    """Pure Python loop split search — O(n_features * n_samples^2)."""
    n_samples, n_features = X.shape
    classes = np.unique(y)
    n_classes = len(classes)
    parent_counts = np.array([(y == c).sum() for c in classes], dtype=float)
    p = parent_counts / parent_counts.sum()
    parent_gini = 1.0 - float(np.dot(p, p))

    best_gain = 0.0
    best_feat = -1
    best_thresh = float("nan")

    for feat in range(n_features):
        col = X[:, feat]
        unique_vals = np.unique(col)
        for thresh in (unique_vals[:-1] + unique_vals[1:]) / 2.0:
            left_mask = col <= thresh
            right_mask = ~left_mask
            n_l = left_mask.sum()
            n_r = right_mask.sum()
            if n_l == 0 or n_r == 0:
                continue
            # Compute gini for each side using Python loops
            gini_l = 1.0 - sum(
                ((y[left_mask] == c).sum() / n_l) ** 2 for c in classes
            )
            gini_r = 1.0 - sum(
                ((y[right_mask] == c).sum() / n_r) ** 2 for c in classes
            )
            gain = parent_gini - (n_l / n_samples) * gini_l - (n_r / n_samples) * gini_r
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh

    return best_feat, best_thresh, best_gain


# ---------------------------------------------------------------------------
# Benchmark 1: vectorised vs loop split search
# ---------------------------------------------------------------------------

def benchmark_split_search():
    print("\n" + "="*60)
    print("BENCHMARK 1: Vectorised vs loop split search")
    print("="*60)

    from numcompute_stream.tree import _best_split

    rng = np.random.RandomState(0)
    sizes = [100, 300, 600]
    n_features = 5
    n_classes = 3

    for n in sizes:
        X = rng.randn(n, n_features)
        y = rng.randint(0, n_classes, size=n)

        _, t_vec, _ = _timeit(lambda: _best_split(X, y, n_classes, "gini", None, 1), n_runs=5)
        _, t_loop, _ = _timeit(lambda: _naive_best_split(X, y), n_runs=5)

        speedup = t_loop / t_vec if t_vec > 0 else float("inf")
        print(f"  n={n:4d}: vectorised={t_vec*1000:.2f}ms  loop={t_loop*1000:.2f}ms  speedup={speedup:.1f}x")


# ---------------------------------------------------------------------------
# Benchmark 2: single tree vs random forest — fit time and accuracy
# ---------------------------------------------------------------------------

def benchmark_tree_vs_forest(n_total=500, chunk_size=50):
    print("\n" + "="*60)
    print("BENCHMARK 2: Single DecisionTree vs RandomForest (streaming)")
    print(f"  n_total={n_total}, chunk_size={chunk_size}")
    print("="*60)

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        csv_path = f.name
    try:
        make_classification_csv(csv_path, n_samples=n_total + 100, n_features=6, n_classes=3)

        # Load test set
        from numcompute_stream.io import load_csv_with_header
        X_all, y_all, _ = load_csv_with_header(csv_path, label_col=-1)
        X_test, y_test = X_all[-100:], y_all[-100:]

        # DecisionTree streaming
        tree = DecisionTreeClassifier(max_depth=5)
        t0 = time.perf_counter()
        for X_c, y_c in csv_chunk_iter(csv_path, chunk_size=chunk_size):
            if len(y_c) == 0: continue
            tree.partial_fit(X_c, y_c)
        tree_time = time.perf_counter() - t0
        tree_acc = tree.score(X_test, y_test)

        # RandomForest streaming
        forest = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0)
        t0 = time.perf_counter()
        for X_c, y_c in csv_chunk_iter(csv_path, chunk_size=chunk_size):
            if len(y_c) == 0: continue
            forest.partial_fit(X_c, y_c)
        forest_time = time.perf_counter() - t0
        forest_acc = forest.score(X_test, y_test)

        print(f"  DecisionTree : train={tree_time:.3f}s  test_acc={tree_acc:.4f}")
        print(f"  RandomForest : train={forest_time:.3f}s  test_acc={forest_acc:.4f}")
        print(f"  Accuracy gain: {(forest_acc - tree_acc)*100:+.2f}%  (RF vs single tree)")
        print(f"  Time overhead: {forest_time / tree_time:.1f}x  (RF vs single tree)")
    finally:
        os.unlink(csv_path)


# ---------------------------------------------------------------------------
# Benchmark 3: streaming vs batch training — accuracy vs chunks seen
# ---------------------------------------------------------------------------

def benchmark_streaming_vs_batch():
    print("\n" + "="*60)
    print("BENCHMARK 3: Streaming partial_fit accuracy progression")
    print("="*60)

    rng = np.random.RandomState(42)
    X = rng.randn(600, 6)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    X_train, y_train = X[:500], y[:500]
    X_test, y_test = X[500:], y[500:]

    chunk_sizes = [25, 50, 100, 250, 500]
    tree = DecisionTreeClassifier(max_depth=5)

    print(f"  {'Chunks':>6} | {'Samples seen':>14} | {'Accuracy':>10}")
    print(f"  {'-'*6}-+-{'-'*14}-+-{'-'*10}")
    n_chunks = 0
    n_seen = 0
    for cs in chunk_sizes:
        start = n_seen
        end = min(n_seen + cs, len(X_train))
        if start >= end:
            break
        tree.partial_fit(X_train[start:end], y_train[start:end])
        n_seen = end
        n_chunks += 1
        acc = tree.score(X_test, y_test)
        print(f"  {n_chunks:>6} | {n_seen:>14} | {acc:>10.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("numcompute_stream Benchmarks")
    print("NumPy version:", np.__version__)

    benchmark_split_search()
    benchmark_tree_vs_forest()
    benchmark_streaming_vs_batch()

    print("\nAll benchmarks complete.")
