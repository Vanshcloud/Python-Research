"""X2: GCN validation traces on BlogCatalog; the published stopping rule is applied to the full trace afterwards."""
from common_rev import OUT, ROOT, np, pd, run_pool, split_from_id  # noqa: I001
import torch

from repro.baselines import gcn
from repro.data.datasets import load
from repro.evaluation.classification import score_predictions
from repro.utils.config import CONFIGS, load_yaml

CFG, CLS = load_yaml(CONFIGS / "methods" / "gcn.yaml"), load_yaml(CONFIGS / "classification.yaml")
PUB = pd.read_csv(ROOT / "results" / "raw" / "classification_main.csv", low_memory=False).query(
    "dataset == 'blogcatalog' and method == 'gcn_identity' and node_set == 'eligible' and decision_rule == 'top_k'")
WDS = CFG["grid"]["weight_decay"]


def job(a):
    frac, seed, wd = a
    torch.set_num_threads(1)
    r = PUB[np.isclose(PUB.train_fraction, frac) & (PUB.seed == seed)].iloc[0]
    g, sp_ = load("blogcatalog"), split_from_id(r.split_id)
    y, a_hat = g.labels.toarray(), gcn.normalized_adjacency(g.adj)
    # same operations, in the same order, as gcn._fit, but without the early stop
    torch.manual_seed(seed)
    model = gcn.GCN(a_hat.shape[0], None, CFG["grid"]["hidden"][0], y.shape[1], CFG["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=wd)
    yt, rows = torch.from_numpy(y.astype(np.float32)), []
    for epoch in range(1, CFG["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a_hat, None)[sp_["inner"]], yt[sp_["inner"]])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(model(a_hat, None)[sp_["validation"]]).numpy()
        f1 = score_predictions(s, y[sp_["validation"]], CLS, rules=["top_k"])[0]["macro_f1"]
        rows.append({"train_fraction": frac, "seed": seed, "weight_decay": wd, "epoch": epoch, "train_loss": loss.item(),
                     "val_macro_f1": f1})
    return rows


def published_rule(f1):
    """(best epoch, best value, last epoch run) under the published early-stopping rule."""
    best, at = -1.0, 0
    for e, v in enumerate(f1, 1):
        if v > best:
            best, at = v, e
        elif e >= CFG["min_epochs"] and e - at >= CFG["patience"]:
            break
    return at, best, e


if __name__ == "__main__":
    jobs = [(f, s, wd) for f, s in [(0.1, 9), (0.3, 3)] + [(0.5, s) for s in range(10)] for wd in WDS]
    df = run_pool("x2", job, jobs)
    out = []
    for (f, s), g in df.groupby(["train_fraction", "seed"]):
        r = PUB[np.isclose(PUB.train_fraction, f) & (PUB.seed == s)].iloc[0]
        trials = []
        for wd in WDS:
            v = g[np.isclose(g.weight_decay, wd, atol=1e-9)].sort_values("epoch").val_macro_f1.values
            at, best, stop = published_rule(v)
            trials.append((best, wd, at, stop, v.max(), int(v.argmax()) + 1, v))
        best, wd, at, stop, *_ = max(trials, key=lambda t: t[0])
        ok = np.isclose(wd, r.selected_weight_decay, atol=1e-9) and at == r.selected_epochs and np.isclose(best, r.val_macro_f1)
        for t in trials:
            out.append({"train_fraction": f, "seed": s, "weight_decay": t[1], "selected": t[1] == wd, "best_epoch": t[2],
                        "stopped_at": t[3], "best_val": t[0], "best_val_1000": t[4], "best_epoch_1000": t[5],
                        "first_epoch_val_above_0.1": int(np.argmax(t[6] > 0.1)) + 1 if (t[6] > 0.1).any() else None,
                        "matches_published": ok, "published_epochs": r.selected_epochs, "published_wd": r.selected_weight_decay,
                        "test_macro_f1_published": r.macro_f1})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "x2_summary.csv", index=False)
    print(o.to_string())
