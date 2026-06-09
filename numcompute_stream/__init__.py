"""numcompute_stream — Streaming decision tree ML toolkit.

Public API
----------
Tree
    DecisionTreeClassifier

Ensemble
    RandomForestClassifier

Preprocessing
    StreamingStandardScaler
    StreamingMinMaxScaler
    StreamingImputer

Pipeline
    StreamingPipeline

Metrics
    accuracy, precision_score, recall_score, f1_score, mse
    confusion_matrix
    StreamingMetrics

I/O
    load_csv
    load_csv_with_header
    csv_chunk_iter
    make_classification_csv

Visualise
    plot_metric_over_chunks
    plot_confusion_matrix
    plot_model_comparison
    plot_multi_model_metric
    plot_learning_curve
"""

from .tree import DecisionTreeClassifier
from .ensemble import RandomForestClassifier
from .preprocessing import StreamingStandardScaler, StreamingMinMaxScaler, StreamingImputer
from .stream_pipeline import StreamingPipeline
from .metrics import (
    accuracy,
    precision_score,
    recall_score,
    f1_score,
    mse,
    confusion_matrix,
    StreamingMetrics,
)
from .io import (
    load_csv,
    load_csv_with_header,
    csv_chunk_iter,
    make_classification_csv,
)
from .visualise import (
    plot_metric_over_chunks,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_multi_model_metric,
    plot_learning_curve,
)

__version__ = "1.0.0"
__all__ = [
    # Tree
    "DecisionTreeClassifier",
    # Ensemble
    "RandomForestClassifier",
    # Preprocessing
    "StreamingStandardScaler",
    "StreamingMinMaxScaler",
    "StreamingImputer",
    # Pipeline
    "StreamingPipeline",
    # Metrics
    "accuracy",
    "precision_score",
    "recall_score",
    "f1_score",
    "mse",
    "confusion_matrix",
    "StreamingMetrics",
    # I/O
    "load_csv",
    "load_csv_with_header",
    "csv_chunk_iter",
    "make_classification_csv",
    # Visualise
    "plot_metric_over_chunks",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_multi_model_metric",
    "plot_learning_curve",
]
