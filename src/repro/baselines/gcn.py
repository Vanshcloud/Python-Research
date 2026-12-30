"""Two-layer GCN (Kipf & Welling, 2017) for multi-label node classification, CPU, full batch.

    H = ReLU(Â X W1 + b1),  logits = Â dropout(H) W2 + b2,  Â = D~^-1/2 (A + I) D~^-1/2
Identity features (X = I) are represented by a learnable n x h matrix, since Â I W1 = Â W1.
Model selection (hidden size, weight decay, number of epochs) uses validation nodes only; the
selected configuration is then retrained on all training nodes for the selected number of epochs.
"""
import itertools

import numpy as np
import scipy.sparse as sp
import torch

from ..evaluation.classification import score_predictions


def normalized_adjacency(adj):
    a = adj.astype(np.float32) + sp.eye(adj.shape[0], dtype=np.float32, format="csr")
    d = np.asarray(a.sum(1)).ravel() ** -0.5
    a = sp.diags(d) @ a @ sp.diags(d)
    a = a.tocoo()
    return torch.sparse_coo_tensor(np.vstack([a.row, a.col]), a.data, a.shape).coalesce().to_sparse_csr()


class _SymmetricSpmm(torch.autograd.Function):
    """y = Â x for symmetric sparse Â; the gradient w.r.t. x is Âᵀ g = Â g (about 1.7x faster than autograd)."""

    @staticmethod
    def forward(ctx, a, x):
        ctx.a = a
        return a @ x

    @staticmethod
    def backward(ctx, grad):
        return None, ctx.a @ grad


propagate = _SymmetricSpmm.apply


def degree_bin_features(adj):
    deg = np.diff(adj.indptr)
    bins = np.where(deg > 0, np.floor(np.log2(np.maximum(deg, 1))).astype(int) + 1, 0)
    x = np.zeros((adj.shape[0], bins.max() + 1), np.float32)
    x[np.arange(len(deg)), bins] = 1.0
    return torch.from_numpy(x)


class GCN(torch.nn.Module):
    def __init__(self, n_nodes, n_features, hidden, n_labels, dropout):
        super().__init__()
        self.identity = n_features is None
        self.w1 = torch.nn.Parameter(torch.empty(n_nodes if self.identity else n_features, hidden))
        self.b1 = torch.nn.Parameter(torch.zeros(hidden))
        self.w2 = torch.nn.Parameter(torch.empty(hidden, n_labels))
        self.b2 = torch.nn.Parameter(torch.zeros(n_labels))
        torch.nn.init.xavier_uniform_(self.w1)
        torch.nn.init.xavier_uniform_(self.w2)
        self.dropout = dropout

    def forward(self, a_hat, x):
        h = self.w1 if self.identity else x @ self.w1
        h = torch.relu(propagate(a_hat, h) + self.b1)
        h = torch.nn.functional.dropout(h, self.dropout, self.training)
        return propagate(a_hat, h @ self.w2) + self.b2


def _fit(a_hat, x, y, fit_idx, n_labels, hidden, wd, cfg, seed, epochs, val_idx=None, val_cfg=None):
    """Train for `epochs` epochs; with val_idx, early-stop on validation Macro-F1 and return the best epoch."""
    torch.manual_seed(seed)
    model = GCN(a_hat.shape[0], None if x is None else x.shape[1], hidden, n_labels, cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=wd)
    yt = torch.from_numpy(y.astype(np.float32))
    best = (-1.0, 0, None)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a_hat, x)[fit_idx], yt[fit_idx])
        loss.backward()
        opt.step()
        if val_idx is not None:
            model.eval()
            with torch.no_grad():
                s = torch.sigmoid(model(a_hat, x)[val_idx]).numpy()
            f1 = score_predictions(s, y[val_idx], val_cfg, rules=[val_cfg["primary_decision_rule"]])[0]["macro_f1"]
            if f1 > best[0]:
                best = (f1, epoch, None)
            elif epoch >= cfg["min_epochs"] and epoch - best[1] >= cfg["patience"]:
                break
    return model, best[0], best[1]


def evaluate(adj, labels, split, cfg, cls_cfg, seed):
    """Select (hidden, weight_decay, epochs) on split['validation'], retrain on split['train'], score split['test']."""
    torch.set_num_threads(1)
    y = labels.toarray()
    a_hat = normalized_adjacency(adj)
    x = None if cfg["features"] == "identity" else degree_bin_features(adj)
    if "fixed" in cfg:  # locked configuration (robustness): no re-selection on the perturbed graph
        hidden, wd, epochs, val_f1 = cfg["grid"]["hidden"][0], cfg["fixed"]["weight_decay"], cfg["fixed"]["epochs"], None
        model, _, _ = _fit(a_hat, x, y, split["train"], y.shape[1], hidden, wd, cfg, seed, epochs)
        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(model(a_hat, x)[split["test"]]).numpy()
        return [dict(r, val_macro_f1=None, selected_hidden=hidden, selected_weight_decay=wd, selected_epochs=epochs,
                     max_epochs=cfg["max_epochs"], locked=True) for r in score_predictions(s, y[split["test"]], cls_cfg)]
    trials = []
    for hidden, wd in itertools.product(cfg["grid"]["hidden"], cfg["grid"]["weight_decay"]):
        _, val_f1, best_epoch = _fit(a_hat, x, y, split["inner"], y.shape[1], hidden, wd, cfg, seed,
                                     cfg["max_epochs"], split["validation"], cls_cfg)
        trials.append((val_f1, hidden, wd, best_epoch))
    val_f1, hidden, wd, epochs = max(trials, key=lambda t: t[0])  # first best in grid order on ties
    model, _, _ = _fit(a_hat, x, y, split["train"], y.shape[1], hidden, wd, cfg, seed, epochs)
    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(model(a_hat, x)[split["test"]]).numpy()
    rows = score_predictions(s, y[split["test"]], cls_cfg)
    for r in rows:
        r.update(val_macro_f1=val_f1, selected_hidden=hidden, selected_weight_decay=wd, selected_epochs=epochs,
                 max_epochs=cfg["max_epochs"])
    return rows
