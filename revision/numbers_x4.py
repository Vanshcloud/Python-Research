# X4: proposals per accepted step, phase shares of E5, and the size of second-order alias tables (sum of squared degrees)
import numpy as np
from repro.data.datasets import load
from repro.experiments.scalability import erdos_renyi

x4 = pd.read_csv(REV / "x4_raw.csv")
assert len(x4) == 75 and x4.walks_identical_to_published_code.all()
SRC4 = "results/revision/x4_raw.csv"
for k, g in (("bc", "blogcatalog"), ("ppi", "ppi"), ("er", "er_100k")):
    d = x4[x4.graph == g].set_index(["p", "q"]).proposals_per_step
    assert d.idxmax() == (0.25, 4.0), g
    add(f"RV4.{k}.max", d.max(), "max over the 25 (p,q) settings, reached at p=0.25, q=4", SRC4, 1)
    add(f"RV4.{k}.p1q1", d[1.0, 1.0], "p=q=1", SRC4, 0)
    add(f"RV4.{k}.median", d.median(), "median over the 25 settings", SRC4, 1)
add("RV4.bc.locked", x4[(x4.graph == "blogcatalog") & (x4.p == 0.25) & (x4.q == 0.25)].proposals_per_step.item(), "locked BlogCatalog setting", SRC4, 1)
e5 = pd.read_csv(RAW / "scalability.csv").query("status == 'valid'")
sh = (e5.walk_seconds / e5.embedding_seconds * 100).groupby([e5.method, e5.n]).median()
tr = (e5.train_seconds / e5.embedding_seconds * 100).groupby([e5.method, e5.n]).median()
add("RV4.e5.walkshare.min", sh.min(), "min over method and size of the median walk share of embedding time, %", "results/raw/scalability.csv", 1)
add("RV4.e5.walkshare.max", sh.max(), "max of the same", "results/raw/scalability.csv", 1)
add("RV4.e5.n2v.walkshare.max", sh["node2vec"].max(), "node2vec only", "results/raw/scalability.csv", 1)
add("RV4.e5.trainshare.min", tr.min(), "min over method and size of the median training share, %", "results/raw/scalability.csv", 0)
add("RV4.e5.trainshare.max", tr.max(), "max of the same", "results/raw/scalability.csv", 0)
for k, adj in (("bc", load("blogcatalog").adj), ("ppi", load("ppi").adj), ("er", erdos_renyi(100_000, 10, 1000))):
    deg = np.diff(adj.indptr).astype(float)
    add(f"RV4.{k}.alias_millions", (deg**2).sum() / 1e6, "sum of squared degrees = entries of all second-order alias tables, millions", "graph degrees", 1)
    add(f"RV4.{k}.alias_per_edge", (deg**2).sum() / deg.sum() * 2, "the same per undirected edge", "graph degrees", 0)
add("RV4.worst_increase", (x4.proposals_per_step.max() - 1) * sh["node2vec"].max(), "(max proposals - 1) x max node2vec walk share: increase of embedding time in % if walk time were proportional to proposals", SRC4 + "; results/raw/scalability.csv", 0)
