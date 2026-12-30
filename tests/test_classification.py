import numpy as np
from sklearn.metrics import f1_score

from repro.evaluation.classification import score_predictions, top_k_predictions


def test_top_k_uses_true_label_count():
    scores = np.array([[0.9, 0.8, 0.1], [0.2, 0.3, 0.7]])
    y = np.array([[1, 0, 1], [0, 0, 1]])
    assert top_k_predictions(scores, y).tolist() == [[1, 1, 0], [0, 0, 1]]


def test_scores_match_sklearn_and_report_absent_labels():
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    s = np.array([[0.9, 0.1, 0.0], [0.6, 0.4, 0.0], [0.7, 0.2, 0.1]])
    cfg = {"f1_zero_division": 0, "decision_rules": ["top_k", "threshold_0.5"]}
    top, thr = score_predictions(s, y, cfg)
    pred = top_k_predictions(s, y)
    assert top["macro_f1"] == f1_score(y, pred, average="macro", zero_division=0)
    assert top["labels_absent"] == 1 and top["macro_f1_present_labels"] > top["macro_f1"]
    assert thr["micro_f1"] == f1_score(y, (s >= 0.5).astype(int), average="micro")


def test_label_without_positives_contributes_zero_whatever_is_predicted():
    """Frozen rule: Macro-F1 averages over ALL labels; a label with no positives in the partition scores 0,
    whether or not it is predicted, so it adds the same constant to every candidate being compared."""
    y = np.array([[1, 0], [1, 0], [0, 0]])
    cfg = {"f1_zero_division": 0, "decision_rules": ["threshold_0.5"]}
    predicted = score_predictions(np.array([[0.9, 0.9], [0.9, 0.1], [0.1, 0.1]]), y, cfg)[0]  # label 1 predicted once
    silent = score_predictions(np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.1]]), y, cfg)[0]      # label 1 never predicted
    assert predicted["macro_f1"] == silent["macro_f1"] == 0.5 and predicted["labels_absent"] == 1
