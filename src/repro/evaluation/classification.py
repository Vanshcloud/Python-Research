"""Multi-label node classification on fixed embeddings: one-vs-rest logistic regression.

For every split the classifier is fitted twice: on split['inner'] and scored on split['validation']
(the only score model selection may use), and on split['train'] and scored on split['test']."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler


def top_k_predictions(scores, y_true):
    """Predict, for each node, its k highest-scoring labels where k = its number of true labels."""
    pred = np.zeros_like(y_true, dtype=np.int8)
    k = y_true.sum(1).astype(int)
    order = np.argsort(-scores, axis=1, kind="stable")
    for i in range(len(k)):
        pred[i, order[i, : k[i]]] = 1
    return pred


def score_predictions(scores, y_true, cfg, rules=None):
    zd = cfg["f1_zero_division"]
    present = np.flatnonzero(y_true.sum(0) > 0)
    rows = []
    for rule in rules or cfg["decision_rules"]:
        pred = top_k_predictions(scores, y_true) if rule == "top_k" else (scores >= 0.5).astype(np.int8)
        rows.append({
            "decision_rule": rule,
            "macro_f1": f1_score(y_true, pred, average="macro", zero_division=zd),
            "micro_f1": f1_score(y_true, pred, average="micro", zero_division=zd),
            # diagnostic: labels without positives in this partition score F1 = zero_division in macro_f1
            "macro_f1_present_labels": f1_score(y_true, pred, average="macro", labels=present, zero_division=zd),
            "labels_absent": int(y_true.shape[1] - len(present)),
        })
    return rows


def _fit_predict(emb, y, fit_idx, pred_idx, cfg, scaling):
    x_fit, x_pred = emb[fit_idx], emb[pred_idx]
    if scaling == "standard":
        sc = StandardScaler().fit(x_fit)
        x_fit, x_pred = sc.transform(x_fit), sc.transform(x_pred)
    c = cfg["classifier"]
    clf = OneVsRestClassifier(LogisticRegression(C=c["C"], penalty=c["penalty"], solver=c["solver"], max_iter=c["max_iter"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(x_fit, y[fit_idx])
        s = clf.predict_proba(x_pred)
    return s, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def evaluate(emb, labels, split, cfg, scaling="none", validation_only=False):
    y = labels.toarray()
    s_val, _ = _fit_predict(emb, y, split["inner"], split["validation"], cfg, scaling)
    val = score_predictions(s_val, y[split["validation"]], cfg, rules=[cfg["primary_decision_rule"]])[0]
    if validation_only:  # pilots: the test partition is never touched
        return [{"decision_rule": cfg["primary_decision_rule"], "val_macro_f1": val["macro_f1"],
                 "val_micro_f1": val["micro_f1"], "val_labels_absent": val["labels_absent"]}]
    s_test, n_conv = _fit_predict(emb, y, split["train"], split["test"], cfg, scaling)
    rows = score_predictions(s_test, y[split["test"]], cfg)
    for r in rows:
        r.update(val_macro_f1=val["macro_f1"], val_labels_absent=val["labels_absent"], convergence_warnings=n_conv)
    return rows
