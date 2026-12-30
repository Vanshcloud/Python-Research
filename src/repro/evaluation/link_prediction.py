"""Edge features from node embeddings (binary operators of [4]) and a logistic-regression edge classifier."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

OPERATORS = {
    "average": lambda a, b: (a + b) / 2,
    "hadamard": lambda a, b: a * b,
    "weighted_l1": lambda a, b: np.abs(a - b),
    "weighted_l2": lambda a, b: (a - b) ** 2,
}


def edge_features(emb, pairs, op):
    return OPERATORS[op](emb[pairs[:, 0]], emb[pairs[:, 1]])


def _xy(emb, pos, neg, op):
    return np.vstack([edge_features(emb, pos, op), edge_features(emb, neg, op)]), \
        np.r_[np.ones(len(pos)), np.zeros(len(neg))]


def evaluate(emb, train_pos, train_neg, test_pos, test_neg, operators, clf_cfg):
    rows = []
    for op in operators:
        x_tr, y_tr = _xy(emb, train_pos, train_neg, op)
        x_te, y_te = _xy(emb, test_pos, test_neg, op)
        clf = LogisticRegression(C=clf_cfg["C"], penalty=clf_cfg["penalty"], solver=clf_cfg["solver"],
                                 max_iter=clf_cfg["max_iter"]).fit(x_tr, y_tr)
        s = clf.decision_function(x_te)
        rows.append({"operator": op, "roc_auc": roc_auc_score(y_te, s), "average_precision": average_precision_score(y_te, s)})
    return rows


def score_rows(scores, n_pos):
    """AUC/AP for unsupervised heuristic scores (positives first)."""
    y = np.r_[np.ones(n_pos), np.zeros(len(scores) - n_pos)]
    return roc_auc_score(y, scores), average_precision_score(y, scores)
