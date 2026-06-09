#!/usr/bin/env python
"""stream_demo.py — Streaming ML demo for numcompute_stream.

This script is the executable version of stream_demo.ipynb.
Run:  python demo/stream_demo.py
"""

import sys
import os
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numcompute_stream.io import make_classification_csv, csv_chunk_iter, load_csv_with_header
from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.ensemble import RandomForestClassifier
from numcompute_stream.preprocessing import StreamingStandardScaler, StreamingImputer
from numcompute_stream.stream_pipeline import StreamingPipeline
from numcompute_stream.metrics import StreamingMetrics
from numcompute_stream.visualise import (
    plot_multi_model_metric,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_learning_curve,
)

print("=" * 65)
print("  numcompute_stream — Streaming Decision Tree Demo")
print("=" * 65)

# -----------------------------------------------------------------------
# 1. Generate a synthetic classification dataset
# -----------------------------------------------------------------------
print("\n[1] Generating synthetic dataset (1000 samples, 6 features, 4 classes)...")

csv_path = os.path.join(tempfile.gettempdir(), "stream_demo_data.csv")
make_classification_csv(csv_path, n_samples=1200, n_features=6, n_classes=4, random_state=7)

# Load once to get test set
X_all, y_all, feature_names = load_csv_with_header(csv_path, label_col=-1)
print(f"   Dataset shape: {X_all.shape},  classes: {np.unique(y_all)}")

# Hold out last 200 as test set
X_train_all, y_train_all = X_all[:1000], y_all[:1000]
X_test, y_test = X_all[1000:], y_all[1000:]
print(f"   Train: {len(X_train_all)} samples, Test: {len(X_test)} samples")

# -----------------------------------------------------------------------
# 2. Streaming training — chunk by chunk
# -----------------------------------------------------------------------
print("\n[2] Streaming training — 10 chunks of 100 samples each...")

CHUNK_SIZE = 100
CLASSES = np.unique(y_all)

# Set up models
tree_pipe = StreamingPipeline([
    ("imputer", StreamingImputer(strategy="mean")),
    ("scaler", StreamingStandardScaler()),
    ("clf", DecisionTreeClassifier(max_depth=6)),
])

forest_pipe = StreamingPipeline([
    ("imputer", StreamingImputer(strategy="mean")),
    ("scaler", StreamingStandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=15, max_depth=5, random_state=42)),
])

sm_tree = StreamingMetrics(classes=CLASSES)
sm_forest = StreamingMetrics(classes=CLASSES)

for chunk_idx, (X_c, y_c) in enumerate(csv_chunk_iter(csv_path, chunk_size=CHUNK_SIZE)):
    if chunk_idx >= 10:   # use only first 10 chunks for training
        break
    if len(y_c) == 0:
        continue

    # Partial-fit both pipelines
    tree_pipe.partial_fit(X_c, y_c, classes=CLASSES)
    forest_pipe.partial_fit(X_c, y_c, classes=CLASSES)

    # Evaluate on test set after this chunk
    y_pred_tree = tree_pipe.predict(X_test)
    y_pred_forest = forest_pipe.predict(X_test)
    sm_tree.update(y_test, y_pred_tree)
    sm_forest.update(y_test, y_pred_forest)

    print(f"   Chunk {chunk_idx+1:2d}/{10}: "
          f"Tree acc={sm_tree.history()['accuracy'][-1]:.3f}  "
          f"Forest acc={sm_forest.history()['accuracy'][-1]:.3f}")

# -----------------------------------------------------------------------
# 3. Final metrics
# -----------------------------------------------------------------------
print("\n[3] Final evaluation on test set:")
print(f"   DecisionTree  — acc={sm_tree.accuracy():.4f}  f1={sm_tree.f1():.4f}")
print(f"   RandomForest  — acc={sm_forest.accuracy():.4f}  f1={sm_forest.f1():.4f}")

# -----------------------------------------------------------------------
# 4. Visualisations
# -----------------------------------------------------------------------
print("\n[4] Generating visualisations...")

out_dir = os.path.join(os.path.dirname(__file__), "..", "demo_outputs")
os.makedirs(out_dir, exist_ok=True)

# 4a. Multi-model accuracy over chunks
fig = plot_multi_model_metric(
    histories={
        "DecisionTree": sm_tree.history(),
        "RandomForest": sm_forest.history(),
    },
    metric="accuracy",
    title="Test Accuracy over Streaming Chunks",
    save_path=os.path.join(out_dir, "accuracy_over_chunks.png"),
)
plt.close(fig)
print("   Saved: demo_outputs/accuracy_over_chunks.png")

# 4b. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
class_names = [str(c) for c in CLASSES]
plot_confusion_matrix(
    sm_tree.confusion_matrix(), class_names=class_names,
    title="DecisionTree — Cumulative Confusion Matrix", ax=axes[0],
)
plot_confusion_matrix(
    sm_forest.confusion_matrix(), class_names=class_names,
    title="RandomForest — Cumulative Confusion Matrix", ax=axes[1],
)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=120)
plt.close(fig)
print("   Saved: demo_outputs/confusion_matrices.png")

# 4c. Model comparison bar chart
fig = plot_model_comparison(
    model_names=["DecisionTree", "RandomForest"],
    metrics={
        "accuracy": [sm_tree.accuracy(), sm_forest.accuracy()],
        "f1_macro": [sm_tree.f1("macro"), sm_forest.f1("macro")],
        "precision": [sm_tree.precision(), sm_forest.precision()],
        "recall": [sm_tree.recall(), sm_forest.recall()],
    },
    title="Model Comparison — Final Metrics",
    save_path=os.path.join(out_dir, "model_comparison.png"),
)
plt.close(fig)
print("   Saved: demo_outputs/model_comparison.png")

# 4d. Learning curve (forest)
fig = plot_learning_curve(
    sm_forest.history(),
    metric="accuracy",
    title="RandomForest Streaming Learning Curve",
    save_path=os.path.join(out_dir, "learning_curve.png"),
)
plt.close(fig)
print("   Saved: demo_outputs/learning_curve.png")

print("\n[DONE] Demo complete.")
print(f"       Output images in: {os.path.abspath(out_dir)}")
