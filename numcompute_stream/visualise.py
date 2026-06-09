"""Visualisation utilities for streaming model evaluation.

All plots use only matplotlib. No seaborn, pandas, or scikit-learn.

Key functions
-------------
plot_metric_over_chunks()  -- line chart of accuracy/F1 over stream chunks
plot_confusion_matrix()    -- heatmap of a confusion matrix ndarray
plot_model_comparison()    -- side-by-side metric bars for multiple models
plot_feature_importance()  -- bar chart from feature importance dict
plot_learning_curve()      -- dual-axis accuracy + data volume chart
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend safe for notebooks too
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ---------------------------------------------------------------------------
# Metric over chunks
# ---------------------------------------------------------------------------

def plot_metric_over_chunks(
    history: dict,
    metric: str = "accuracy",
    model_label: str = "Model",
    title: str | None = None,
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot a streaming metric over chunk indices.

    Parameters
    ----------
    history : dict
        Output of StreamingMetrics.history() or a dict with a key ``metric``
        mapping to a list of floats.
    metric : str, default='accuracy'
    model_label : str
    title : str, optional
    ax : matplotlib Axes, optional
    save_path : str, optional  -- if provided, figure is saved here

    Returns
    -------
    matplotlib Figure
    """
    if metric not in history:
        raise KeyError(f"metric '{metric}' not found in history. Keys: {list(history.keys())}")

    values = history[metric]
    chunks = np.arange(1, len(values) + 1)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    ax.plot(chunks, values, marker="o", linewidth=1.8, markersize=4, label=model_label)
    ax.set_xlabel("Chunk index")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or f"{metric.title()} over streaming chunks")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(True, alpha=0.3)
    ax.legend()

    if standalone:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120)
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    C: np.ndarray,
    class_names: list[str] | None = None,
    title: str = "Confusion Matrix",
    ax: plt.Axes | None = None,
    save_path: str | None = None,
    cmap: str = "Blues",
) -> plt.Figure:
    """Plot a confusion matrix as an annotated heatmap.

    Parameters
    ----------
    C : ndarray of shape (n_classes, n_classes)
    class_names : list of str, optional
    title : str
    ax, save_path, cmap : see module docstring

    Returns
    -------
    matplotlib Figure
    """
    C = np.asarray(C, dtype=int)
    n = C.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(n)]

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(4, n), max(4, n)))
    else:
        fig = ax.figure

    im = ax.imshow(C, interpolation="nearest", cmap=cmap)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(ticks)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    # Annotate cells
    thresh = C.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(
                j, i, str(C[i, j]),
                ha="center", va="center",
                color="white" if C[i, j] > thresh else "black",
                fontsize=9,
            )

    if standalone:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120)
    return fig


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

def plot_model_comparison(
    model_names: list[str],
    metrics: dict[str, list[float]],
    title: str = "Model Comparison",
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing multiple models across metrics.

    Parameters
    ----------
    model_names : list of str
        e.g. ['DecisionTree', 'RandomForest']
    metrics : dict mapping metric_name -> list of values (one per model)
        e.g. {'accuracy': [0.85, 0.91], 'f1_macro': [0.83, 0.90]}
    title : str
    ax, save_path : see module docstring

    Returns
    -------
    matplotlib Figure
    """
    n_models = len(model_names)
    metric_names = list(metrics.keys())
    n_metrics = len(metric_names)

    x = np.arange(n_metrics)
    width = 0.7 / n_models

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(6, 2 * n_metrics), 5))
    else:
        fig = ax.figure

    colors = plt.cm.tab10(np.linspace(0, 0.9, n_models))
    for i, (name, color) in enumerate(zip(model_names, colors)):
        vals = [metrics[m][i] for m in metric_names]
        offsets = x + (i - n_models / 2 + 0.5) * width
        bars = ax.bar(offsets, vals, width=width, label=name, color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(axis="y", alpha=0.3)

    if standalone:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120)
    return fig


# ---------------------------------------------------------------------------
# Multi-model metric over chunks
# ---------------------------------------------------------------------------

def plot_multi_model_metric(
    histories: dict[str, dict],
    metric: str = "accuracy",
    title: str | None = None,
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the same metric for multiple models on the same axis.

    Parameters
    ----------
    histories : dict mapping model_name -> history_dict
        Each history_dict must contain a key ``metric``.
    metric : str, default='accuracy'
    title, ax, save_path : see module docstring

    Returns
    -------
    matplotlib Figure
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 4))
    else:
        fig = ax.figure

    colors = plt.cm.tab10(np.linspace(0, 0.9, len(histories)))
    for (name, hist), color in zip(histories.items(), colors):
        if metric not in hist:
            continue
        vals = hist[metric]
        chunks = np.arange(1, len(vals) + 1)
        ax.plot(chunks, vals, marker="o", linewidth=1.8, markersize=4,
                label=name, color=color)

    ax.set_xlabel("Chunk index")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or f"{metric.title()} over streaming chunks")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(True, alpha=0.3)
    ax.legend()

    if standalone:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120)
    return fig


# ---------------------------------------------------------------------------
# Learning curve (accuracy + cumulative sample count)
# ---------------------------------------------------------------------------

def plot_learning_curve(
    history: dict,
    metric: str = "accuracy",
    title: str = "Streaming Learning Curve",
    save_path: str | None = None,
) -> plt.Figure:
    """Dual-axis chart: accuracy over chunks + cumulative sample count.

    Parameters
    ----------
    history : dict with keys ``metric`` and 'n_samples'
    metric : str, default='accuracy'
    title : str
    save_path : str, optional

    Returns
    -------
    matplotlib Figure
    """
    values = history.get(metric, [])
    n_samples = history.get("n_samples", [])

    fig, ax1 = plt.subplots(figsize=(9, 4))
    chunks = np.arange(1, len(values) + 1)

    color_acc = "#2196F3"
    ax1.plot(chunks, values, color=color_acc, marker="o", linewidth=2,
             markersize=4, label=metric.title())
    ax1.set_xlabel("Chunk index")
    ax1.set_ylabel(metric.title(), color=color_acc)
    ax1.tick_params(axis="y", labelcolor=color_acc)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax1.grid(True, alpha=0.2)

    if n_samples:
        ax2 = ax1.twinx()
        cumulative = np.cumsum(n_samples)
        color_n = "#FF5722"
        ax2.fill_between(chunks, cumulative, alpha=0.2, color=color_n)
        ax2.plot(chunks, cumulative, color=color_n, linewidth=1.5,
                 linestyle="--", label="Cumulative samples")
        ax2.set_ylabel("Cumulative samples", color=color_n)
        ax2.tick_params(axis="y", labelcolor=color_n)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    ax1.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig
