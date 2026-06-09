# numcompute_stream

A streaming, decision tree–based machine learning framework built with **NumPy only** (+ matplotlib for visualisation).

Extends the original NumCompute package with incremental learning, ensemble methods, and real-time metric tracking.

---

## Features

| Module | Key Classes / Functions |
|--------|------------------------|
| `tree.py` | `DecisionTreeClassifier` — CART tree, `partial_fit()`, NaN-safe |
| `ensemble.py` | `RandomForestClassifier` — bootstrap aggregation, `partial_fit()` |
| `preprocessing.py` | `StreamingStandardScaler` (Welford), `StreamingMinMaxScaler`, `StreamingImputer` |
| `stream_pipeline.py` | `StreamingPipeline` — chains transformers + estimator with `partial_fit()` |
| `metrics.py` | `accuracy`, `f1_score`, `precision_score`, `recall_score`, `confusion_matrix`, `StreamingMetrics` |
| `io.py` | `load_csv`, `load_csv_with_header`, `csv_chunk_iter`, `make_classification_csv` |
| `visualise.py` | `plot_metric_over_chunks`, `plot_confusion_matrix`, `plot_model_comparison`, `plot_learning_curve` |

---

## Requirements

```
numpy
matplotlib
pytest        # for tests only
```

Install:
```bash
pip install numpy matplotlib pytest
```



## Project Structure

```
numcompute_stream/
├── numcompute_stream/
│   ├── __init__.py         # clean public API
│   ├── tree.py             # DecisionTreeClassifier
│   ├── ensemble.py         # RandomForestClassifier
│   ├── preprocessing.py    # Streaming scalers + imputer
│   ├── stream_pipeline.py  # StreamingPipeline
│   ├── metrics.py          # Metrics + StreamingMetrics
│   ├── io.py               # CSV I/O + chunk iterator
│   └── visualise.py        # Matplotlib visualisations
├── tests/
│   └── test_numcompute_stream.py   # 61 unit tests
├── benchmark/
│   └── run_benchmark.py
├── demo/
│   ├── stream_demo.ipynb
│   └── stream_demo.py
└── README.md
```

---

## Running Tests

```bash
cd numcompute_stream
pytest tests/ -v
```

Expected: **61 passed** in ~3s.

---

## Running the Demo

```bash
python demo/stream_demo.py
```

---

## Running Benchmarks

```bash
python benchmark/run_benchmark.py
```

Observed benchmark results:

| Streaming accuracy progression | Accuracy improved from 84% to 98% |

---

## Streaming API

All core classes follow this pattern:

```python
# Batch mode (standard)
model.fit(X_train, y_train)

# Streaming mode (incremental)
model.partial_fit(X_chunk, y_chunk)           # call repeatedly
model.partial_fit(X_chunk2, y_chunk2)

y_pred = model.predict(X_test)
```

---

## Design Decisions

1. CART splits are vectorised**: cumulative one-hot counting avoids inner Python loops during split search.
2. StreamingStandardScaler uses Welford's algorithm**: O(1) per chunk, numerically stable, no full-history storage.
3. RandomForest buffers all data**: each `partial_fit()` rebuilds the forest on accumulated data (suitable for moderate stream sizes up to ~10k rows).
4. NaN handling**: NaN features route samples to the larger child during tree traversal; NaN columns are detected  and skipped during split search.
5. `StreamingPipeline` auto-detects** whether each step supports `partial_fit()` and falls back to `fit()` if not.

---

## Constraints

- No scikit-learn, pandas, PyTorch, or other ML/data libraries
- Only: `numpy`, `matplotlib`, standard library
