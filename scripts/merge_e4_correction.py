"""E4 post-hoc correction (EXPERIMENT_PROTOCOL_FROZEN.md section 15, M1), analysis only: trains nothing.

    python scripts/merge_e4_correction.py

Inputs (never modified): results/raw/link_prediction_main.csv (original E4, superseded for node2vec_selected only),
results/raw/link_prediction_tuned_corrected.csv (corrected node2vec_selected rerun).
Writes
  results/raw/link_prediction_final.csv        every original row EXCEPT node2vec_selected (all stages), numerically
                                               equal to the source after the CSV round trip (not byte-identical: float
                                               and empty-cell serialisation may differ) + every corrected
                                               node2vec_selected row (new run_ids). No value edited.
  results/aggregated/link_prediction_correction_comparison.csv   per dataset x protocol x seed x operator: old/new
                                               selected (p, q), validation score, test ROC-AUC, selection_changed
  results/aggregated/link_prediction_correction_summary.csv      per dataset x protocol x operator: means, change
  results/aggregated/link_prediction_original_contamination.csv  per dataset x seed: held-out test positives (and
                                               final test negatives) inside the ORIGINAL validation-negative sets"""
import _env  # noqa: F401

import numpy as np
import pandas as pd

from repro.data import splits
from repro.data.datasets import load
from repro.utils.config import ROOT

RAW, AGG = ROOT / "results" / "raw", ROOT / "results" / "aggregated"
TUNED = "node2vec_selected"
old = pd.read_csv(RAW / "link_prediction_main.csv")
new = pd.read_csv(RAW / "link_prediction_tuned_corrected.csv")
assert set(new.method) == {TUNED} and not set(old.run_id) & set(new.run_id)

final = pd.concat([old[old.method != TUNED], new[old.columns]], ignore_index=True)
test = final[final.stage == "test"]
assert len(test) == len(old[old.stage == "test"]) and not test.duplicated(["dataset", "method", "seed", "protocol", "operator"]).any()
assert (final[final.method != TUNED].reset_index(drop=True)
        .equals(old[old.method != TUNED][old.columns].reset_index(drop=True)))  # untouched rows are numerically equal
final.to_csv(RAW / "link_prediction_final.csv", index=False)

k = ["dataset", "protocol", "seed", "operator"]
t_old, t_new = (x[(x.method == TUNED) & (x.stage == "test")].set_index(k) for x in (old, new))
cmp_ = pd.DataFrame({"old_p": t_old.p, "old_q": t_old.q, "new_p": t_new.p, "new_q": t_new.q,
                     "old_validation_auc": t_old.selection_score, "new_validation_auc": t_new.selection_score,
                     "old_test_roc_auc": t_old.roc_auc, "new_test_roc_auc": t_new.roc_auc,
                     "old_run_id": t_old.run_id, "new_run_id": t_new.run_id}).reset_index()
cmp_["selection_changed"] = (cmp_.old_p != cmp_.new_p) | (cmp_.old_q != cmp_.new_q)
cmp_["test_auc_change"] = cmp_.new_test_roc_auc - cmp_.old_test_roc_auc
assert len(cmp_) == len(t_old) == len(t_new) and cmp_.notna().all().all()
cmp_.to_csv(AGG / "link_prediction_correction_comparison.csv", index=False)

g = cmp_.groupby(["dataset", "protocol", "operator"])
summ = pd.DataFrame({"seeds": g.size(), "seeds_selection_changed": g.selection_changed.sum(),
                     "old_mean_roc_auc": g.old_test_roc_auc.mean(), "new_mean_roc_auc": g.new_test_roc_auc.mean(),
                     "old_sd_roc_auc": g.old_test_roc_auc.std(), "new_sd_roc_auc": g.new_test_roc_auc.std(),
                     "max_abs_seed_change": g.test_auc_change.apply(lambda s: s.abs().max())}).reset_index()
summ["mean_change"] = summ.new_mean_roc_auc - summ.old_mean_roc_auc
summ.to_csv(AGG / "link_prediction_correction_summary.csv", index=False)

key = lambda e: set(map(tuple, np.sort(np.asarray(e), axis=1).tolist()))
rows = []
for d, sids in old.groupby("dataset").split_id.unique().items():
    edges = key(splits._edges(load(d).adj))
    for sid in sorted(sids):
        z = np.load(ROOT / "data" / "processed" / "splits" / f"{sid}.npz", allow_pickle=True)
        tp, tn = key(z["test_pos"]), key(z["test_neg"])
        for name in ["inner_train_neg", "inner_test_neg", "inner_strict_train_neg", "inner_strict_test_neg"]:
            s = key(z[name])
            rows.append({"dataset": d, "split_id": sid, "set": name, "size": len(s),
                         "full_graph_edges": len(s & edges), "heldout_test_positives": len(s & tp),
                         "final_test_negatives": len(s & tn)})
contam = pd.DataFrame(rows)
contam.to_csv(AGG / "link_prediction_original_contamination.csv", index=False)

print(summ.to_string(index=False))
print(contam.groupby(["dataset", "set"])[["size", "heldout_test_positives", "final_test_negatives"]].mean().round(1))
print(f"{RAW / 'link_prediction_final.csv'}: {len(final)} rows ({len(new)} corrected)")
