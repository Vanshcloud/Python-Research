import numpy as np
import pandas as pd
import scipy.sparse as sp

from repro.data.datasets import Graph, preprocess, statistics
from repro.evaluation.statistics import aggregate, holm, paired_tests


def test_preprocess_symmetrises_binarises_and_drops_self_loops():
    a = sp.csr_matrix(np.array([[1, 2, 0], [0, 0, 1], [0, 0, 0]]))
    adj, loops = preprocess(a)
    assert loops == 1
    assert adj.toarray().tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]


def test_statistics_counts_undirected_edges_once():
    adj, loops = preprocess(sp.csr_matrix(np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0]])))
    lab = sp.csr_matrix(np.array([[1, 1], [0, 1], [0, 0]]))
    s = statistics(Graph("toy", adj, lab, {"raw_nnz": 5, "raw_self_loops": loops, "self_loops_removed": True, "raw_sha256": "x"}))
    assert (s["edges"], s["mean_degree"], s["multi_label_nodes"], s["unlabeled_nodes"], s["connected_components"]) == (2, 4 / 3, 1, 1, 1)


def test_aggregate_uses_sample_std():
    raw = pd.DataFrame({"method": ["a"] * 3, "macro_f1": [0.1, 0.2, 0.3], "micro_f1": [1, 1, 1]})
    out = aggregate(raw, ["method"]).iloc[0]
    assert np.isclose(out.macro_f1_mean, 0.2) and np.isclose(out.macro_f1_std, 0.1) and out.macro_f1_n == 3


def test_paired_tests_pair_by_seed_and_report_effect_sizes():
    raw = pd.DataFrame({"g": 0, "method": ["a"] * 6 + ["b"] * 6, "seed": list(range(6)) * 2,
                        "macro_f1": [1, 2, 3, 4, 5, 6] + [0, 1, 2, 3, 4, 5.5]})
    r = paired_tests(raw, "a", "b", ["g"], "macro_f1").iloc[0]
    d = np.array([1, 1, 1, 1, 1, 0.5])
    assert r.n == 6 and np.isclose(r.mean_diff, d.mean()) and np.isclose(r.cohens_dz, d.mean() / d.std(ddof=1))
    assert r.ci95_low < r.mean_diff < r.ci95_high and r.t_p < 0.001 and np.isclose(r.wilcoxon_p, 2 / 64)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_ppi_isolated_nodes_had_only_a_self_loop():
    """Manuscript claim (Sec. III-A): every PPI node isolated after preprocessing had a self-loop as its only entry."""
    import pytest
    import scipy.io as sio
    from repro.utils.config import ROOT
    path = ROOT / "data" / "raw" / "Homo_sapiens.mat"
    if not path.exists():
        pytest.skip("PPI raw file not downloaded")
    raw = sp.csr_matrix(sio.loadmat(path)["network"])
    raw = ((raw + raw.T) != 0).astype(np.int8).tocsr()
    adj, _ = preprocess(raw)
    isolated = np.diff(adj.indptr) == 0
    assert isolated.sum() == 30
    assert (raw.diagonal()[isolated] != 0).all() and (np.diff(raw.indptr)[isolated] == 1).all()
