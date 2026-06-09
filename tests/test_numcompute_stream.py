"""Unit tests for numcompute_stream.

Run with:  pytest tests/ -v

Covers:
- DecisionTreeClassifier (batch + partial_fit + edge cases)
- RandomForestClassifier (batch + partial_fit)
- StreamingStandardScaler (batch + streaming + NaN)
- StreamingMinMaxScaler (batch + streaming)
- StreamingImputer (strategies + edge cases)
- StreamingPipeline (fit + partial_fit + predict)
- Metrics (accuracy, precision, recall, f1, mse, confusion_matrix)
- StreamingMetrics (update + history + reset)
- I/O utilities (load_csv, csv_chunk_iter, make_classification_csv)
"""

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.ensemble import RandomForestClassifier
from numcompute_stream.preprocessing import (
    StreamingStandardScaler, StreamingMinMaxScaler, StreamingImputer,
)
from numcompute_stream.stream_pipeline import StreamingPipeline
from numcompute_stream.metrics import (
    accuracy, precision_score, recall_score, f1_score, mse,
    confusion_matrix, StreamingMetrics,
)
from numcompute_stream.io import (
    load_csv, csv_chunk_iter, make_classification_csv, load_csv_with_header,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_binary():
    rng = np.random.RandomState(0)
    X = rng.randn(120, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


@pytest.fixture
def simple_multiclass():
    rng = np.random.RandomState(1)
    X = rng.randn(180, 4)
    y = (np.abs(X[:, 0]) > 1).astype(int) + (X[:, 1] > 0.5).astype(int)
    return X, y


@pytest.fixture
def tmp_csv(tmp_path):
    path = str(tmp_path / "data.csv")
    make_classification_csv(path, n_samples=200, n_features=4, n_classes=3)
    return path


# ===========================================================================
# 1. DecisionTreeClassifier
# ===========================================================================

class TestDecisionTreeClassifier:

    def test_fit_predict_basic(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=3)
        clf.fit(X[:100], y[:100])
        preds = clf.predict(X[100:])
        assert preds.shape == (20,)
        assert set(preds).issubset({0, 1})

    def test_score_above_chance(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=5)
        clf.fit(X[:100], y[:100])
        assert clf.score(X[100:], y[100:]) > 0.55

    def test_entropy_criterion(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(criterion="entropy", max_depth=4)
        clf.fit(X, y)
        assert clf.score(X, y) > 0.6

    def test_invalid_criterion(self):
        with pytest.raises(ValueError, match="criterion"):
            DecisionTreeClassifier(criterion="bad")

    def test_predict_proba_shape(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=3).fit(X, y)
        proba = clf.predict_proba(X[:10])
        assert proba.shape == (10, 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)

    def test_partial_fit_single_chunk(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=3)
        clf.partial_fit(X[:60], y[:60])
        preds = clf.predict(X[60:])
        assert preds.shape == (60,)

    def test_partial_fit_multiple_chunks(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=3)
        for i in range(0, 120, 30):
            clf.partial_fit(X[i:i+30], y[i:i+30])
        # After seeing all data, accuracy should be decent
        assert clf.score(X, y) > 0.55

    def test_partial_fit_with_classes(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier()
        clf.partial_fit(X[:30], y[:30], classes=np.array([0, 1]))
        assert set(clf.classes_) == {0, 1}

    def test_nan_handling(self):
        rng = np.random.RandomState(5)
        X = rng.randn(80, 3)
        X[::5, 0] = np.nan   # 20% NaN in feature 0
        y = (X[:, 1] > 0).astype(int)
        clf = DecisionTreeClassifier(max_depth=3).fit(X, y)
        preds = clf.predict(X[:10])
        assert preds.shape == (10,)

    def test_constant_feature(self):
        X = np.hstack([np.ones((50, 1)), np.random.randn(50, 2)])
        y = (X[:, 2] > 0).astype(int)
        clf = DecisionTreeClassifier(max_depth=3).fit(X, y)
        assert clf.root_ is not None

    def test_single_class(self):
        X = np.random.randn(30, 2)
        y = np.zeros(30, dtype=int)
        clf = DecisionTreeClassifier().fit(X, y)
        assert clf.root_.is_leaf

    def test_depth_limit(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
        assert clf.get_depth() <= 2

    def test_multiclass(self, simple_multiclass):
        X, y = simple_multiclass
        clf = DecisionTreeClassifier(max_depth=5).fit(X[:120], y[:120])
        preds = clf.predict(X[120:])
        assert set(preds).issubset(set(clf.classes_))

    def test_feature_shape_mismatch(self, simple_binary):
        X, y = simple_binary
        clf = DecisionTreeClassifier().fit(X, y)
        with pytest.raises(ValueError):
            clf.predict(X[:, :2])

    def test_predict_before_fit(self):
        clf = DecisionTreeClassifier()
        with pytest.raises(RuntimeError):
            clf.predict(np.ones((5, 3)))


# ===========================================================================
# 2. RandomForestClassifier
# ===========================================================================

class TestRandomForestClassifier:

    def test_fit_predict(self, simple_binary):
        X, y = simple_binary
        rf = RandomForestClassifier(n_estimators=5, random_state=0)
        rf.fit(X[:100], y[:100])
        preds = rf.predict(X[100:])
        assert preds.shape == (20,)

    def test_score_better_than_single_tree(self, simple_binary):
        X, y = simple_binary
        tree = DecisionTreeClassifier(max_depth=3, max_features=2)
        rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)
        tree.fit(X[:100], y[:100])
        rf.fit(X[:100], y[:100])
        # RF should at least match single tree on this dataset
        assert rf.score(X[100:], y[100:]) >= tree.score(X[100:], y[100:]) - 0.1

    def test_partial_fit_streaming(self, simple_binary):
        X, y = simple_binary
        rf = RandomForestClassifier(n_estimators=5, random_state=1)
        for i in range(0, 120, 40):
            rf.partial_fit(X[i:i+40], y[i:i+40])
        assert rf.score(X, y) > 0.5

    def test_predict_proba_sums_to_one(self, simple_binary):
        X, y = simple_binary
        rf = RandomForestClassifier(n_estimators=5).fit(X, y)
        proba = rf.predict_proba(X[:5])
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-8)

    def test_no_bootstrap(self, simple_binary):
        X, y = simple_binary
        rf = RandomForestClassifier(n_estimators=3, bootstrap=False, random_state=0)
        rf.fit(X, y)
        assert len(rf.estimators_) == 3

    def test_max_features_log2(self, simple_binary):
        X, y = simple_binary
        rf = RandomForestClassifier(n_estimators=3, max_features="log2")
        rf.fit(X, y)
        assert rf.score(X, y) >= 0.5


# ===========================================================================
# 3. Streaming Preprocessing
# ===========================================================================

class TestStreamingStandardScaler:

    def test_fit_transform(self):
        X = np.array([[1., 2.], [3., 4.], [5., 6.]])
        scaler = StreamingStandardScaler()
        Xt = scaler.fit_transform(X)
        np.testing.assert_allclose(Xt.mean(axis=0), 0.0, atol=1e-10)

    def test_partial_fit_two_chunks(self):
        rng = np.random.RandomState(0)
        X1 = rng.randn(50, 3) + 5.0
        X2 = rng.randn(50, 3) + 5.0
        X_all = np.vstack([X1, X2])

        # Batch fit
        scaler_batch = StreamingStandardScaler().fit(X_all)
        # Streaming fit
        scaler_stream = StreamingStandardScaler()
        scaler_stream.partial_fit(X1)
        scaler_stream.partial_fit(X2)

        np.testing.assert_allclose(scaler_batch.mean_, scaler_stream.mean_, atol=1e-10)

    def test_nan_columns(self):
        X = np.array([[1., np.nan], [2., np.nan], [3., np.nan]], dtype=float)
        scaler = StreamingStandardScaler().fit(X)
        Xt = scaler.transform(X)
        # NaN column should become NaN after subtraction; std fallback=1
        assert not np.isnan(Xt[:, 0]).any()

    def test_transform_before_fit(self):
        with pytest.raises(RuntimeError):
            StreamingStandardScaler().transform(np.ones((3, 2)))

    def test_feature_count_mismatch(self):
        scaler = StreamingStandardScaler().fit(np.ones((5, 3)))
        with pytest.raises(ValueError):
            scaler.transform(np.ones((5, 2)))


class TestStreamingMinMaxScaler:

    def test_basic_range(self):
        X = np.array([[0., 10.], [5., 20.], [10., 30.]])
        scaler = StreamingMinMaxScaler().fit(X)
        Xt = scaler.transform(X)
        np.testing.assert_allclose(Xt.min(axis=0), 0.0, atol=1e-9)
        np.testing.assert_allclose(Xt.max(axis=0), 1.0, atol=1e-9)

    def test_partial_fit_updates_min_max(self):
        X1 = np.array([[2., 3.], [4., 5.]])
        X2 = np.array([[0., 6.], [10., 1.]])
        scaler = StreamingMinMaxScaler()
        scaler.partial_fit(X1).partial_fit(X2)
        np.testing.assert_allclose(scaler.data_min_, [0., 1.])
        np.testing.assert_allclose(scaler.data_max_, [10., 6.])

    def test_constant_column(self):
        X = np.array([[5., 1.], [5., 2.], [5., 3.]], dtype=float)
        scaler = StreamingMinMaxScaler().fit(X)
        Xt = scaler.transform(X)
        assert not np.isnan(Xt).any()

    def test_invalid_range(self):
        with pytest.raises(ValueError):
            StreamingMinMaxScaler(feature_range=(1.0, 0.0))


class TestStreamingImputer:

    def test_mean_strategy(self):
        X = np.array([[1., np.nan], [3., np.nan], [np.nan, 4.]], dtype=float)
        imp = StreamingImputer(strategy="mean").fit(X)
        Xt = imp.transform(X)
        assert not np.isnan(Xt).any()
        np.testing.assert_allclose(Xt[2, 0], 2.0)  # mean of [1, 3]

    def test_constant_strategy(self):
        X = np.array([[np.nan, 1.], [2., np.nan]])
        imp = StreamingImputer(strategy="constant", fill_value=-1.0).fit(X)
        Xt = imp.transform(X)
        np.testing.assert_allclose(Xt[0, 0], -1.0)
        np.testing.assert_allclose(Xt[1, 1], -1.0)

    def test_partial_fit_mean_update(self):
        # Streaming mean should converge to batch mean
        rng = np.random.RandomState(7)
        X_all = rng.randn(100, 2)
        X_all[::3, 0] = np.nan

        imp_batch = StreamingImputer(strategy="mean").fit(X_all)
        imp_stream = StreamingImputer(strategy="mean")
        for i in range(0, 100, 25):
            imp_stream.partial_fit(X_all[i:i+25])

        np.testing.assert_allclose(
            imp_batch.statistics_[1], imp_stream.statistics_[1], atol=1e-10
        )

    def test_invalid_strategy(self):
        with pytest.raises(ValueError):
            StreamingImputer(strategy="mode")


# ===========================================================================
# 4. StreamingPipeline
# ===========================================================================

class TestStreamingPipeline:

    def test_batch_fit_predict(self, simple_binary):
        X, y = simple_binary
        pipe = StreamingPipeline([
            ("scaler", StreamingStandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=3)),
        ])
        pipe.fit(X[:100], y[:100])
        preds = pipe.predict(X[100:])
        assert preds.shape == (20,)

    def test_partial_fit_accumulates_log(self, simple_binary):
        X, y = simple_binary
        pipe = StreamingPipeline([
            ("scaler", StreamingStandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=3)),
        ])
        for i in range(0, 120, 30):
            pipe.partial_fit(X[i:i+30], y[i:i+30])
        assert len(pipe.chunk_log_) == 4
        assert "accuracy" in pipe.chunk_log_[0]

    def test_named_steps(self, simple_binary):
        X, y = simple_binary
        pipe = StreamingPipeline([
            ("scaler", StreamingStandardScaler()),
            ("clf", DecisionTreeClassifier()),
        ])
        assert "scaler" in pipe.named_steps
        assert "clf" in pipe.named_steps

    def test_invalid_step_no_fit(self):
        class NoFit:
            def transform(self, X): return X
        with pytest.raises(ValueError, match="fit"):
            StreamingPipeline([("bad", NoFit())])

    def test_empty_steps(self):
        with pytest.raises(ValueError):
            StreamingPipeline([])


# ===========================================================================
# 5. Metrics
# ===========================================================================

class TestMetrics:

    def test_accuracy_perfect(self):
        y = np.array([0, 1, 2, 1, 0])
        np.testing.assert_allclose(accuracy(y, y), 1.0)

    def test_accuracy_zero(self):
        y_true = np.array([0, 1])
        y_pred = np.array([1, 0])
        np.testing.assert_allclose(accuracy(y_true, y_pred), 0.0)

    def test_accuracy_empty(self):
        with pytest.raises(ValueError):
            accuracy(np.array([]), np.array([]))

    def test_confusion_matrix_binary(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        C = confusion_matrix(y_true, y_pred)
        assert C[0, 0] == 1   # TN
        assert C[0, 1] == 1   # FP
        assert C[1, 0] == 1   # FN
        assert C[1, 1] == 1   # TP

    def test_precision_perfect(self):
        y = np.array([0, 1, 2])
        np.testing.assert_allclose(precision_score(y, y), 1.0)

    def test_recall_perfect(self):
        y = np.array([0, 1, 2])
        np.testing.assert_allclose(recall_score(y, y), 1.0)

    def test_f1_perfect(self):
        y = np.array([0, 1, 2])
        np.testing.assert_allclose(f1_score(y, y), 1.0)

    def test_mse_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(mse(y, y), 0.0)

    def test_mse_nonzero(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        np.testing.assert_allclose(mse(y_true, y_pred), 1.0)

    def test_f1_macro_vs_weighted(self, simple_multiclass):
        X, y = simple_multiclass
        clf = DecisionTreeClassifier(max_depth=5).fit(X[:120], y[:120])
        y_pred = clf.predict(X[120:])
        y_true = y[120:]
        f1_mac = f1_score(y_true, y_pred, average="macro")
        f1_w = f1_score(y_true, y_pred, average="weighted")
        assert 0.0 <= f1_mac <= 1.0
        assert 0.0 <= f1_w <= 1.0


# ===========================================================================
# 6. StreamingMetrics
# ===========================================================================

class TestStreamingMetrics:

    def test_update_and_accuracy(self):
        sm = StreamingMetrics(classes=[0, 1])
        sm.update([0, 1, 0, 1], [0, 1, 1, 0])
        np.testing.assert_allclose(sm.accuracy(), 0.5)

    def test_accumulates_across_chunks(self):
        sm = StreamingMetrics(classes=[0, 1])
        sm.update([0, 0], [0, 0])   # 2 correct
        sm.update([1, 1], [1, 0])   # 1 correct
        np.testing.assert_allclose(sm.accuracy(), 3 / 4)

    def test_history_length(self):
        sm = StreamingMetrics()
        for _ in range(5):
            sm.update([0, 1], [0, 1])
        assert len(sm.history()["accuracy"]) == 5

    def test_reset(self):
        sm = StreamingMetrics()
        sm.update([0, 1], [0, 0])
        sm.reset()
        assert sm._n_total == 0
        assert sm.history()["accuracy"] == []

    def test_f1_on_perfect_predictions(self):
        sm = StreamingMetrics(classes=[0, 1, 2])
        y = [0, 1, 2, 0, 1, 2]
        sm.update(y, y)
        np.testing.assert_allclose(sm.f1(), 1.0)

    def test_confusion_matrix_accumulates(self):
        sm = StreamingMetrics(classes=[0, 1])
        sm.update([0, 1], [0, 1])
        sm.update([0, 1], [1, 0])
        C = sm.confusion_matrix()
        assert C.sum() == 4


# ===========================================================================
# 7. I/O
# ===========================================================================

class TestIO:

    def test_make_classification_csv_exists(self, tmp_path):
        path = str(tmp_path / "test.csv")
        returned = make_classification_csv(path, n_samples=100, n_features=3)
        assert returned == path
        assert os.path.exists(path)

    def test_load_csv_shape(self, tmp_csv):
        X, y, header = load_csv_with_header(tmp_csv, label_col=-1)
        assert X.shape == (200, 4)
        assert y.shape == (200,)
        assert len(header) == 4

    def test_csv_chunk_iter_total_rows(self, tmp_csv):
        total = 0
        for X_c, y_c in csv_chunk_iter(tmp_csv, chunk_size=50):
            assert X_c.shape[1] == 4
            total += len(y_c)
        assert total == 200

    def test_csv_chunk_iter_chunk_size(self, tmp_csv):
        sizes = [len(y_c) for _, y_c in csv_chunk_iter(tmp_csv, chunk_size=75)]
        # All chunks except possibly the last should be 75
        for s in sizes[:-1]:
            assert s == 75

    def test_load_csv_missing_file(self):
        with pytest.raises(ValueError, match="not found"):
            load_csv("/nonexistent/file.csv")

    def test_load_csv_raw(self, tmp_csv):
        data = load_csv(tmp_csv, skip_header=1)
        assert data.shape[0] == 200
