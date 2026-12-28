"""
Arbovirus transmission topology (dengue, chikungunya, zika) — Discrete Morse Theory.

Same method as the published `main.py` (kept unchanged for reproducibility),
rewritten to be:
  * fast      — vectorised correlations / scores (minutes instead of hours)
  * correct   — explicit SINAN case definitions (the legacy `classi_fin == 1`
                filter never matches modern SINAN codes, so it silently used all
                notifications)
  * deterministic — integer IBGE codes, sorted node order
  * multi-disease — dengue, chikungunya, zika

Usage:
    python arbo_topology.py --disease dengue --years 2023 2024 2025 2026
    python arbo_topology.py --disease all
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

# --- method knobs: identical defaults to legacy main.py ----------------------
MIN_CORRELATION = 0.7
TOPK_TEMPORAL = 15
MIN_CASES_PER_NODE = 0
BETWEENNESS_K = 100
BETWEENNESS_SEED = 42

USECOLS = ["ID_MN_RESI", "COMUNINF", "TPAUTOCTO", "CLASSI_FIN", "SEM_PRI",
           "HOSPITALIZ", "EVOLUCAO"]

# SINAN CLASSI_FIN codes. "probable" = every notification not discarded, which
# is how the Ministry of Health reports arbovirus burden.
DISEASES = {
    "dengue": {"prefix": "DENG", "discarded": {5}, "confirmed": {10, 11, 12}},
    "chikungunya": {"prefix": "CHIK", "discarded": {5}, "confirmed": {13}},
    "zika": {"prefix": "ZIKA", "discarded": {2}, "confirmed": {1}},
}

log = logging.getLogger("arbo")


# ----------------------------------------------------------------- loading ---
def _read_dbc(path: Path) -> pd.DataFrame:
    from dbfread import DBF
    from pyreaddbc import dbc2dbf

    dbf = path.with_suffix(".dbf")
    if not dbf.exists():
        dbc2dbf(str(path), str(dbf))
    return pd.DataFrame(iter(DBF(str(dbf), encoding="iso-8859-1")))


def load_cases(disease: str, year: int, case_def: str = "probable") -> pd.DataFrame:
    spec = DISEASES[disease]
    stem = f"{spec['prefix']}BR{str(year)[-2:]}"
    csv, dbc = RAW / f"{stem}.csv", RAW / f"{stem}.dbc"
    if csv.exists():
        df = pd.read_csv(csv, usecols=lambda c: c in USECOLS, low_memory=False)
    elif dbc.exists():
        df = _read_dbc(dbc)
        df = df[[c for c in USECOLS if c in df.columns]]
    else:
        raise FileNotFoundError(f"{csv} / {dbc} — run fetch_data.py")

    for c in USECOLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan

    n_raw = len(df)
    cf = df["CLASSI_FIN"]
    if case_def == "probable":
        df = df[~cf.isin(spec["discarded"])]
    elif case_def == "confirmed":
        df = df[cf.isin(spec["confirmed"])]
    elif case_def != "all":
        raise ValueError(case_def)

    df = df[df["ID_MN_RESI"].notna() & (df["ID_MN_RESI"] > 0)].copy()
    df["ID_MN_RESI"] = df["ID_MN_RESI"].astype(np.int64)
    df["COMUNINF"] = df["COMUNINF"].where(df["COMUNINF"] > 0)
    log.info("%s %s: %s notifications -> %s %s cases", disease, year, f"{n_raw:,}",
             f"{len(df):,}", case_def)

    if MIN_CASES_PER_NODE > 0:
        vc = df["ID_MN_RESI"].value_counts()
        df = df[df["ID_MN_RESI"].isin(vc[vc >= MIN_CASES_PER_NODE].index)]
    return df


# ------------------------------------------------------------------ method ---
@dataclass
class Result:
    disease: str
    year: int
    graph: nx.DiGraph
    cases: pd.Series                       # per municipality
    risk: dict
    critical: dict
    hub: dict
    betweenness: dict
    n_imported_cases: int
    n_import_edges: int
    n_temporal_edges: int
    meta: dict = field(default_factory=dict)


def build_network(df: pd.DataFrame):
    nodes = sorted(df["ID_MN_RESI"].unique().tolist())
    node_set = set(nodes)
    G = nx.DiGraph()
    G.add_nodes_from(nodes)

    # 1) import edges: COMUNINF -> ID_MN_RESI, distance 1/(1+count).
    imp = df[(df["TPAUTOCTO"] == 2) & df["COMUNINF"].notna()]
    flows: dict = defaultdict(int)          # insertion order = first appearance
    for s, t in zip(imp["COMUNINF"].astype(np.int64), imp["ID_MN_RESI"]):
        if s != t:
            flows[(s, t)] += 1
    n_imp = 0
    for (s, t), c in flows.items():
        if s in node_set and t in node_set:
            G.add_edge(s, t, weight=1.0 / (1.0 + c), flow_type="import", count=c)
            n_imp += 1

    # 2) temporal edges: weekly series correlation, top-K per node over threshold.
    weeks = sorted(df["SEM_PRI"].dropna().unique())
    n_temp = 0
    if weeks:
        wi = {w: i for i, w in enumerate(weeks)}
        ni = {m: i for i, m in enumerate(nodes)}
        X = np.zeros((len(nodes), len(weeks)))
        sub = df[df["SEM_PRI"].notna()]
        np.add.at(X, (sub["ID_MN_RESI"].map(ni).to_numpy(),
                      sub["SEM_PRI"].map(wi).to_numpy()), 1)
        ok = X.std(axis=1) > 0
        idx = np.flatnonzero(ok)
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(X[idx])
        np.fill_diagonal(C, -np.inf)
        C[~np.isfinite(C)] = -np.inf
        # Legacy breaks exact-correlation ties by float noise (~1e-16); round so
        # ties resolve by IBGE code and runs are reproducible.
        C = np.round(C, 9)
        for r, i in enumerate(idx):
            row = C[r]
            cand = np.flatnonzero(row >= MIN_CORRELATION)
            if cand.size == 0:
                continue
            # stable sort desc by corr, ties by node order (matches legacy)
            order = cand[np.argsort(-row[cand], kind="stable")][:TOPK_TEMPORAL]
            u = nodes[i]
            for c in order:
                v = nodes[idx[c]]
                if not G.has_edge(u, v):
                    G.add_edge(u, v, weight=1.0 - row[c], flow_type="temporal",
                               corr=float(row[c]))
                    n_temp += 1
    return G, len(imp), n_imp, n_temp


def risk_scores(df: pd.DataFrame, nodes) -> dict:
    """Legacy scalar field: log1p(cases) + 0.8*severity + 0.6*importation.

    (The legacy 'trend' term is always 0 — it compares two 10-row slices by
    .count() — so it is omitted without changing results.)"""
    g = df.groupby("ID_MN_RESI")
    n = g.size()
    hosp = g["HOSPITALIZ"].apply(lambda s: (s == 1).sum()) / n
    death = g["EVOLUCAO"].apply(lambda s: (s == 2).sum()) / n
    imp = g["TPAUTOCTO"].apply(lambda s: (s == 2).sum()) / n
    raw = np.log1p(n) + 0.8 * (2.0 * hosp + 10.0 * death) + 0.6 * (1.5 * imp)
    raw = raw.reindex(nodes).fillna(0.0)
    mx = raw.max()
    return (raw / mx if mx > 0 else raw).to_dict()


def discrete_morse(G: nx.DiGraph, f: dict) -> dict:
    """Legacy greedy gradient pairing + neighbourhood classification."""
    edges = sorted(G.edges(), key=lambda e: abs(f[e[0]] - f[e[1]]), reverse=True)
    paired: set = set()
    pairs = {}
    for u, v in edges:
        if u in pairs or v in pairs:   # legacy checks keys only
            continue
        if f[u] < f[v]:
            pairs[u] = v; paired.update((u, v))
        elif f[v] < f[u]:
            pairs[v] = u; paired.update((u, v))
    crit = {"maxima": [], "saddles": [], "minima": []}
    for node in G.nodes():
        if node in paired:
            continue
        nb = list(G.successors(node)) + list(G.predecessors(node))
        if not nb:
            continue
        s, ns = f[node], [f[x] for x in nb]
        if s >= max(ns):
            crit["maxima"].append(node)
        elif s <= min(ns):
            crit["minima"].append(node)
        else:
            crit["saddles"].append(node)
    return crit


def hub_scores(G, f, crit):
    sccs = list(nx.strongly_connected_components(G))
    giant = max(sccs, key=len) if sccs else set(G)
    Gc = G.subgraph(sorted(giant)).copy()
    k = min(BETWEENNESS_K, len(Gc))
    bc = dict.fromkeys(G, 0.0)
    bc.update(nx.betweenness_centrality(Gc, k=k, seed=BETWEENNESS_SEED, weight=None))
    dc = dict.fromkeys(G, 0.0)
    dc.update(nx.degree_centrality(Gc))
    sad, mx = set(crit["saddles"]), set(crit["maxima"])
    hub = {n: 1.5 * (n in sad) + 1.2 * (n in mx) + f[n] + 2.0 * bc[n] + dc[n]
           for n in G}
    return hub, bc, len(giant)


def analyze(disease: str, year: int, case_def: str = "probable") -> Result:
    df = load_cases(disease, year, case_def)
    G, n_imp_cases, n_imp, n_temp = build_network(df)
    f = risk_scores(df, list(G.nodes()))
    crit = discrete_morse(G, f)
    hub, bc, giant = hub_scores(G, f, crit)
    cases = df["ID_MN_RESI"].value_counts()
    weeks = df["SEM_PRI"].dropna()
    return Result(disease, year, G, cases, f, crit, hub, bc, n_imp_cases, n_imp,
                  n_temp, meta={"giant_scc": giant, "case_def": case_def,
                                "sem_min": int(weeks.min()) if len(weeks) else None,
                                "sem_max": int(weeks.max()) if len(weeks) else None})


# ----------------------------------------------------------------- outputs ---
def municipality_names() -> dict:
    p = RAW / "ibge_municipios.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    out = {}
    for m in data:
        try:
            uf = m["microrregiao"]["mesorregiao"]["UF"]["sigla"]
        except (TypeError, KeyError):
            uf = (m.get("regiao-imediata") or {}).get("regiao-intermediaria", {}).get("UF", {}).get("sigla", "")
        out[int(str(m["id"])[:6])] = (m["nome"], uf)
    return out


def summarize(r: Result, names: dict) -> tuple[pd.DataFrame, dict]:
    G = r.graph
    kind = {n: "saddle" for n in r.critical["saddles"]}
    kind.update({n: "maximum" for n in r.critical["maxima"]})
    kind.update({n: "minimum" for n in r.critical["minima"]})
    rows = [{
        "ibge": n, "name": names.get(n, ("", ""))[0], "uf": names.get(n, ("", ""))[1],
        "cases": int(r.cases.get(n, 0)), "risk_score": r.risk[n],
        "hub_score": r.hub[n], "morse_type": kind.get(n, "regular"),
        "degree": G.degree(n), "in_degree": G.in_degree(n),
        "out_degree": G.out_degree(n), "betweenness": r.betweenness[n],
    } for n in G]
    t = pd.DataFrame(rows).sort_values("hub_score", ascending=False)
    t.insert(0, "rank", range(1, len(t) + 1))

    is_crit = t["morse_type"] != "regular"
    a, b = t.loc[is_crit, "hub_score"], t.loc[~is_crit, "hub_score"]
    tt = stats.ttest_ind(a, b, equal_var=True) if len(a) > 1 and len(b) > 1 else None
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)) if tt else np.nan
    rho = stats.spearmanr(t["hub_score"], t["cases"])
    sad = t[t["morse_type"] == "saddle"]
    n = G.number_of_nodes()
    s = {
        "disease": r.disease, "year": r.year, **r.meta,
        "cases": int(r.cases.sum()), "municipalities": n,
        "imported_cases": r.n_imported_cases,
        "edges": G.number_of_edges(), "import_edges": r.n_import_edges,
        "temporal_edges": r.n_temporal_edges,
        "avg_degree": 2 * G.number_of_edges() / n if n else 0,
        "density": nx.density(G),
        "maxima": len(r.critical["maxima"]), "saddles": len(r.critical["saddles"]),
        "minima": len(r.critical["minima"]),
        "critical": int(is_crit.sum()), "pct_critical": float(is_crit.mean() * 100),
        "hub_critical_mean": float(a.mean()) if len(a) else None,
        "hub_noncritical_mean": float(b.mean()) if len(b) else None,
        "t_stat": float(tt.statistic) if tt else None,
        "cohens_d": float((a.mean() - b.mean()) / pooled) if tt else None,
        "spearman_hub_cases": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "saddle_median_cases": float(sad["cases"].median()) if len(sad) else None,
        "saddle_pct_in_top_quartile_cases": float((sad["cases"] >= t["cases"].quantile(.75)).mean() * 100) if len(sad) else None,
    }
    return t, s


def run(disease: str, years: list[int], case_def: str) -> list[dict]:
    names = municipality_names()
    out = []
    for y in years:
        try:
            r = analyze(disease, y, case_def)
        except FileNotFoundError as e:
            log.warning("skip %s %s: %s", disease, y, e)
            continue
        table, s = summarize(r, names)
        d = RESULTS / disease / str(y)
        d.mkdir(parents=True, exist_ok=True)
        table.to_csv(d / "municipalities.csv", index=False)
        table.head(20).to_csv(d / "transmission_hubs_top20.csv", index=False)
        (d / "summary.json").write_text(json.dumps(s, indent=2))
        log.info("%s %s | cases=%s nodes=%s edges=%s crit=%s (max %s / sad %s / min %s) rho=%.2f",
                 disease, y, f"{s['cases']:,}", s["municipalities"], f"{s['edges']:,}",
                 s["critical"], s["maxima"], s["saddles"], s["minima"], s["spearman_hub_cases"])
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue", choices=[*DISEASES, "all"])
    ap.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    ap.add_argument("--case-def", default="probable", choices=["probable", "confirmed", "all"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    diseases = list(DISEASES) if a.disease == "all" else [a.disease]
    allsum = []
    for d in diseases:
        allsum += run(d, a.years, a.case_def)
    if allsum:
        RESULTS.mkdir(exist_ok=True)
        cmp = pd.DataFrame(allsum)
        p = RESULTS / f"comparison_{a.case_def}.csv"
        if p.exists():  # merge with earlier runs of other diseases
            old = pd.read_csv(p)
            old = old[~old.set_index(["disease", "year"]).index.isin(cmp.set_index(["disease", "year"]).index)]
            cmp = pd.concat([old, cmp])
        cmp.sort_values(["disease", "year"]).to_csv(p, index=False)


if __name__ == "__main__":
    main()
