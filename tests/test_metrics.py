import numpy as np
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from trace_reproduce.metrics import classification_metrics, aggregate_replicas


@pytest.mark.parametrize("classes", [2, 4])
def test_metrics_match_sklearn(classes):
    rng = np.random.default_rng(11)
    truth, prediction = rng.integers(classes, size=(2, 173))
    row = classification_metrics(truth, prediction, classes)
    assert row["accuracy_percent"] == pytest.approx(100 * accuracy_score(truth, prediction))
    assert row["macro_f1"] == pytest.approx(f1_score(truth, prediction, average="macro"))
    assert row["kappa"] == pytest.approx(cohen_kappa_score(truth, prediction))


def test_subject_first_aggregation():
    rows = [{"subject": subject, "replica": replica, "accuracy_percent": accuracy,
             "macro_f1": accuracy / 100, "kappa": 0.5}
            for subject, replica, accuracy in [(1, 1, 50), (1, 2, 70), (2, 1, 80), (2, 2, 100)]]
    result = aggregate_replicas(rows)
    assert result["metrics"]["accuracy_percent"]["mean"] == 75
    assert result["metrics"]["accuracy_percent"]["sample_sd"] == pytest.approx(np.std([60, 90], ddof=1))
