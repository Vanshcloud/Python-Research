# X2: GCN validation traces on BlogCatalog
x2 = pd.read_csv(REV / "x2_summary.csv")
assert len(x2) == 36
SRC2 = "results/revision/x2_summary.csv"
sel = x2[x2.selected]
assert len(sel) == 12
add("RV2.n_runs", 12, "traced runs (three collapsed, nine other 50% splits)", SRC2, 0)
add("RV2.n_match", int(sel.matches_published.sum()), "runs whose published epoch, weight decay and validation score are recovered exactly", SRC2, 0)
col = {(0.1, 9): "c0", (0.3, 3): "c1", (0.5, 6): "c2"}
x2["key"] = [col.get((round(f, 1), s)) for f, s in zip(x2.train_fraction, x2.seed)]
for k, g in x2.dropna(subset=["key"]).groupby("key"):
    s = g[g.selected].iloc[0]
    add(f"RV2.{k}.best_epoch", s.best_epoch, "selected epoch", SRC2, 0)
    add(f"RV2.{k}.stopped_at", s.stopped_at, "stopping epoch of the selected weight decay", SRC2, 0)
    add(f"RV2.{k}.best_val", s.best_val, "best validation Macro-F1 before the stop", SRC2)
    add(f"RV2.{k}.best_val_1000", s.best_val_1000, "best validation Macro-F1 of the same configuration within 1000 epochs without stopping", SRC2)
    add(f"RV2.{k}.leave", "never" if pd.isna(s["first_epoch_val_above_0.1"]) else int(s["first_epoch_val_above_0.1"]), "first epoch with validation Macro-F1 > 0.1", SRC2, 0)
    add(f"RV2.{k}.stops", ", ".join(str(int(v)) for v in g.sort_values("weight_decay").stopped_at), "stopping epochs for the three weight decays", SRC2)
    add(f"RV2.{k}.escaped", int((g.best_val > 0.1).sum()), "weight decays (of 3) that left the plateau before the stop", SRC2, 0)
    add(f"RV2.{k}.escaped_1000", int((g.best_val_1000 > 0.1).sum()), "weight decays (of 3) that leave the plateau within 1000 epochs", SRC2, 0)
ok = x2[x2.key.isna()]
add("RV2.ok.leave_min", ok["first_epoch_val_above_0.1"].min(), "earliest epoch at which the 27 other traces pass 0.1", SRC2, 0)
add("RV2.ok.leave_median", ok["first_epoch_val_above_0.1"].median(), "median of the same", SRC2, 0)
add("RV2.ok.leave_max", ok["first_epoch_val_above_0.1"].max(), "latest", SRC2, 0)
add("RV2.ok.never", int(ok["first_epoch_val_above_0.1"].isna().sum()), "of the 27 other traces, how many never pass 0.1 in 1000 epochs", SRC2, 0)
add("RV2.ok.stopped_on_plateau", int((ok.best_val <= 0.1).sum()), "of the 27 other traces, how many the stopping rule ends on the plateau", SRC2, 0)
# Added after the traces were seen: split by weight decay, which turned out to decide whether a run can learn at all
L = "first_epoch_val_above_0.1"
w0, wp = x2[x2.weight_decay == 0], x2[x2.weight_decay > 0]
assert len(w0) == 12 and len(wp) == 24
add("RV2.wd0.n_left", int(w0[L].notna().sum()), "of 12 traces without weight decay, how many pass validation Macro-F1 0.1 within 1000 epochs", SRC2, 0)
add("RV2.wd0.leave_min", w0[L].min(), "earliest epoch at which they do", SRC2, 0)
add("RV2.wd0.leave_max", w0[L].max(), "latest", SRC2, 0)
add("RV2.wdpos.n_left", int(wp[L].notna().sum()), "of 24 traces with non-zero weight decay, how many pass 0.1", SRC2, 0)
for k, g in w0.dropna(subset=["key"]).groupby("key"):
    s = g.iloc[0]
    add(f"RV2.{k}.wd0.stop", s.stopped_at, "stopping epoch without weight decay", SRC2, 0)
    add(f"RV2.{k}.wd0.val", s.best_val, "its best validation Macro-F1 before the stop", SRC2, 4)
    add(f"RV2.{k}.wd0.val1000", s.best_val_1000, "best validation Macro-F1 of the same model within 1000 epochs", SRC2)
add("RV2.c2.val4", x2[(x2.key == "c2") & x2.selected].best_val.item(), "validation Macro-F1 of the selected (non-zero weight decay) model", SRC2, 4)
# the statements made in the text
assert w0[L].notna().all() and wp[L].isna().all()
assert (w0.dropna(subset=["key"]).stopped_at < w0.dropna(subset=["key"])[L]).all() and (w0[w0.key.isna()].stopped_at > w0[w0.key.isna()][L]).all()
assert x2[x2.selected & x2.key.isna()].weight_decay.eq(0).all()  # all nine successful runs
assert x2[x2.selected & x2.key.isin(["c0", "c1"])].weight_decay.eq(0).all() and x2[x2.selected & (x2.key == "c2")].weight_decay.item() == 5e-5
