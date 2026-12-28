"""Municipality-season feature table for the prediction experiments.

For each disease, year and cut-off week W: everything is computed from weeks 1..W of
that year (plus earlier years); targets come from weeks W+1..W+H. No look-ahead.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from . import geo, topology as T
from .panels import DER, ROOT

TAU = 0.3          # persistence threshold in log10 units (a focus ≥ 2x its saddle level)
H = 12             # prediction horizon, weeks
N_BOOT = 30
EPIDEMIC = 300.0   # cases / 100k over the horizon (Brazilian MoH "high incidence")
AT_RISK = 50.0     # cases / 100k in weeks 1..W below which a municipality is "not yet affected"


class Space:
    """Static spatial objects shared by all seasons."""
    def __init__(self):
        self.nd = geo.nodes()
        self.ids = self.nd.index.to_numpy()
        self.n = len(self.ids)
        self.pop = self.nd["pop"].to_numpy()
        idx = {m: i for i, m in enumerate(self.ids)}
        G = geo.contiguity()
        self.nbrs = [np.array(sorted(idx[u] for u in G[m]), dtype=int) for m in self.ids]
        r, c = zip(*[(i, j) for i, nb in enumerate(self.nbrs) for j in nb])
        A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(self.n, self.n))
        self.W1 = sparse.diags(1 / A.sum(1).A1) @ A                  # row-normalised lag
        A2 = ((A @ A + A) > 0).astype(float); A2.setdiag(0); A2.eliminate_zeros()
        self.W2 = sparse.diags(1 / np.maximum(A2.sum(1).A1, 1)) @ A2
        fl = geo.radiation_flows()
        # M[i, j] = probability that a trip from j ends in i  -> inflow exposure of i
        self.M = sparse.csr_matrix((fl["p"], (fl["dst"].map(idx), fl["src"].map(idx))), shape=(self.n, self.n))
        self.static = self._centrality(fl, idx)

    def _centrality(self, fl, idx):
        cache = DER / "centrality.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n))
        w = fl["p"].to_numpy() * self.pop[fl["src"].map(idx).to_numpy()]      # expected trips
        keep = w >= np.quantile(w, 0.5)
        g.add_weighted_edges_from(zip(fl["src"].map(idx)[keep], fl["dst"].map(idx)[keep], w[keep]))
        for _, _, d in g.edges(data=True):
            d["dist"] = 1.0 / d["weight"]
        bc = nx.betweenness_centrality(g, k=400, seed=1, weight="dist")
        pr = nx.pagerank(g, weight="weight")
        out = pd.DataFrame({
            "log_pop": np.log10(self.pop),
            "log_density": np.log10(self.pop / self.nd["area_km2"].to_numpy()),
            "x": self.nd["x"].to_numpy(), "y": self.nd["y"].to_numpy(),
            "mob_betweenness": [bc[i] for i in range(self.n)],
            "mob_pagerank": [pr[i] for i in range(self.n)],
            "mob_instrength": np.log10(1 + np.bincount(fl["dst"].map(idx)[keep], weights=w[keep], minlength=self.n)),
            "contig_degree": [len(x) for x in self.nbrs],
        })
        out.to_parquet(cache, index=False)
        return out


def weekly_matrix(disease: str, sp: Space) -> dict[int, np.ndarray]:
    w = pd.read_parquet(DER / f"{disease}_weekly.parquet")
    w = w[w["ibge"].isin(sp.ids)]
    pos = pd.Series(np.arange(sp.n), index=sp.ids)
    out = {}
    for y, g in w.groupby("year"):
        X = np.zeros((sp.n, 53))
        np.add.at(X, (pos[g["ibge"]].to_numpy(), g["week"].to_numpy() - 1), g["cases"].to_numpy())
        out[int(y)] = X
    return out


def legacy_labels(disease: str, year: int, sp: Space) -> pd.DataFrame:
    p = ROOT / "results" / "legacy_method" / disease / str(year) / "municipalities.csv"
    z = pd.DataFrame({"legacy_saddle_prev": 0.0, "legacy_max_prev": 0.0, "legacy_hub_prev": 0.0}, index=sp.ids)
    if p.exists():
        t = pd.read_csv(p).set_index("ibge").reindex(sp.ids)
        z["legacy_saddle_prev"] = (t["morse_type"] == "saddle").astype(float).to_numpy()
        z["legacy_max_prev"] = (t["morse_type"] == "maximum").astype(float).to_numpy()
        z["legacy_hub_prev"] = t["hub_score"].fillna(0).to_numpy()
    return z.reset_index(drop=True)


def volume_block(X: dict, y: int, W: int, sp: Space, prefix: str = "") -> pd.DataFrame:
    """Case-volume, spatial and history features (the baseline)."""
    early = X[y][:, :W].sum(1)
    f = T.field(early, sp.pop)
    inc = 1e5 * early / sp.pop
    prev = X.get(y - 1)
    fprev = T.field(prev.sum(1), sp.pop) if prev is not None else np.full(sp.n, np.nan)
    hist = [T.field(X[k].sum(1), sp.pop) for k in (y - 2, y - 3) if k in X]
    last4, prior4 = X[y][:, max(W - 4, 0):W].sum(1), X[y][:, max(W - 8, 0):max(W - 4, 0)].sum(1)
    d = pd.DataFrame({
        "f": f, "log_cases": np.log10(1 + early),
        "lag1": sp.W1 @ f, "lag2": sp.W2 @ f,
        "mob_exposure": np.log10(1 + sp.M @ inc),
        "growth": np.log10((1 + last4) / (1 + prior4)),
        "lag1_growth": sp.W1 @ np.log10((1 + last4) / (1 + prior4)),
        "f_prev": fprev, "lag1_prev": sp.W1 @ np.nan_to_num(fprev) if prev is not None else np.nan,
        "f_hist": np.mean(hist, axis=0) if hist else np.nan,
    })
    # seasonality of the same windows in the previous year (what happened after week W last year)
    d["prev_late"] = (np.log10(1 + 1e5 * prev[:, W:W + H].sum(1) / sp.pop) if prev is not None else np.nan)
    return d.add_prefix(prefix)


def topo_block(X: dict, y: int, W: int, sp: Space, rng, prefix: str = "") -> pd.DataFrame:
    early = X[y][:, :W].sum(1)
    t = T.node_features(early, sp.pop, sp.nbrs, TAU, n_boot=N_BOOT, rng=rng).drop(columns=["f"])
    if (y - 1) in X:                                  # last season's full-year topology
        p = T.node_features(X[y - 1].sum(1), sp.pop, sp.nbrs, TAU)
        for c in ("is_bridge", "bridge_pers", "d_bridge", "d_peak", "depth", "frontier"):
            t[c + "_prevyr"] = p[c].to_numpy()
    return t.add_prefix(prefix + "t_")


def build(disease: str, Ws=(4, 6, 8, 10, 12), with_dengue: bool = False) -> pd.DataFrame:
    sp = Space()
    X = weekly_matrix(disease, sp)
    XD = weekly_matrix("dengue", sp) if with_dengue else None
    rng = np.random.default_rng(20261228)
    last_week = {y: int(np.flatnonzero(X[y].sum(0))[-1]) + 1 for y in X}
    rows = []
    for y in sorted(X):
        if (y - 1) not in X:
            continue
        for W in Ws:
            if W + H > last_week[y]:
                continue
            late = X[y][:, W:W + H].sum(1)
            late_inc = 1e5 * late / sp.pop
            early_inc = 1e5 * X[y][:, :W].sum(1) / sp.pop
            d = pd.concat([
                pd.DataFrame({"disease": disease, "year": y, "W": W, "ibge": sp.ids,
                              "uf": sp.ids // 10000, "pop": sp.pop,
                              "y_late": np.log10(1 + late_inc), "late_cases": late,
                              "at_risk": early_inc < AT_RISK,
                              "y_takeoff": ((late_inc >= EPIDEMIC) & (late >= 5)).astype(int)}),
                sp.static, volume_block(X, y, W, sp), topo_block(X, y, W, sp, rng),
                legacy_labels(disease, y - 1, sp),
            ], axis=1)
            if with_dengue:
                d = pd.concat([d, volume_block(XD, y, W, sp, "dg_"), topo_block(XD, y, W, sp, rng, "dg_")], axis=1)
                # first-ever establishment: never reached 100/100k in any earlier year
                ever = np.max([1e5 * X[k].sum(1) / sp.pop for k in X if k < y], axis=0)
                d["naive_area"] = ever < 100.0
            rows.append(d)
        print(disease, y, "done", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(DER / f"features_{disease}.parquet", index=False)
    return out


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:] or ["dengue", "chikungunya"]:
        t = build(d, with_dengue=(d == "chikungunya"))
        print(d, t.shape, "takeoff rate among at-risk:", round(t.loc[t.at_risk, "y_takeoff"].mean(), 4))
