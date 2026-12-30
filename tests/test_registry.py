"""RESULTS_REGISTRY.csv must agree with the files it cites (run scripts/build_registry.py first)."""
import pandas as pd
import pytest

from repro.utils.config import ROOT

REG = ROOT / "results" / "RESULTS_REGISTRY.csv"
pytestmark = pytest.mark.skipif(not REG.exists(), reason="registry not built")


def test_registry_matches_sources():
    r = pd.read_csv(REG).set_index("result_id")
    s = pd.read_csv(ROOT / "results/aggregated/classification_main_summary.csv")
    ref = s[(s.dataset == "blogcatalog") & (s.method == "deepwalk") & (s.train_fraction == 0.5)
            & (s.node_set == "eligible") & (s.decision_rule == "top_k")].macro_f1_mean.item()
    assert r.loc["E1.bc.deepwalk.macro.f50", "mean"] == pytest.approx(ref, abs=1e-12)

    c = pd.read_csv(ROOT / "results/statistics/classification_main_confirmatory.csv")
    for _, row in c.iterrows():
        key = f"C.{'bc' if row.dataset == 'blogcatalog' else 'ppi'}.{'deepwalk' if row.method_b == 'deepwalk' else 'n2v11'}"
        assert r.loc[key, "adjusted_p_value_if_applicable"] == pytest.approx(row.t_p_holm, abs=1e-12)
        assert r.loc[key, "status"] == "CONFIRMATORY"
    assert (r.status == "CONFIRMATORY").sum() == 4

    single = r[r.status == "SINGLE_RUN_ENDPOINT"]
    assert len(single) == 8 and (single.n == 1).all()
    assert single.get("range_min", pd.Series(dtype=float)).isna().all()  # no range/error bar for n = 1


def test_e4_tuned_node2vec_comes_from_the_corrected_run():
    """M1 correction: manuscript E4 numbers for node2vec_selected must come from the corrected rerun, every other
    E4 number from the original run (rows numerically equal to the source)."""
    r = pd.read_csv(REG).set_index("result_id")
    raw = ROOT / "results/raw"
    new, old = pd.read_csv(raw / "link_prediction_tuned_corrected.csv"), pd.read_csv(raw / "link_prediction_main.csv")
    for d, k in [("blogcatalog", "bc"), ("ppi", "ppi")]:
        for proto in ["standard", "strict"]:
            t = new[(new.stage == "test") & (new.dataset == d) & (new.protocol == proto) & (new.operator == "hadamard")]
            assert len(t) == 10
            assert r.loc[f"E4.{k}.{proto}.n2vtuned.had", "mean"] == pytest.approx(t.roc_auc.mean(), abs=1e-12)
        o = old[(old.stage == "test") & (old.dataset == d) & (old.method == "deepwalk") & (old.protocol == "standard")
                & (old.operator == "average")]
        assert r.loc[f"E4.{k}.standard.deepwalk.avg", "mean"] == pytest.approx(o.roc_auc.mean(), abs=1e-12)
    assert "link_prediction_final" in r.loc["E4.bc.standard.n2vtuned.had", "raw_source"]
