"""Descriptive topology: regime effect, recurrence of bridges, cross-disease overlap,
and validation of the mobility model against documented importations."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from . import topology as T
from .features import Space, weekly_matrix, TAU
from .panels import DER, ROOT

OUT = ROOT / "results" / "topology"
TAUS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def counts(cases, sp, taus=TAUS):
    mt = T.merge_tree(T.field(cases, sp.pop), sp.nbrs)
    fin = mt.pers[np.isfinite(mt.pers)]
    return mt, {**{f"peaks_{t}": len(mt.peaks(t)) for t in taus},
                **{f"bridges_{t}": len(mt.bridges(t)) for t in taus},
                "total_persistence": float(fin.sum()), "field_sd": float(mt.f.std()),
                "field_mean": float(mt.f.mean())}


def yearly(disease, sp, X, n_null=200, seed=0):
    rng = np.random.default_rng(seed)
    rows, bridge_sets, node_rows = [], {}, []
    for y in sorted(X):
        c = X[y].sum(1)
        mt, r = counts(c, sp)
        f = mt.f
        # null 1: same values, spatial arrangement destroyed
        perm = np.array([list(counts_from_field(rng.permutation(f), sp).values()) for _ in range(n_null)])
        # null 2: no spatial heterogeneity at all (homogeneous Poisson at the national rate)
        lam = sp.pop * c.sum() / sp.pop.sum()
        hom = np.array([list(counts_from_field(T.field(rng.poisson(lam).astype(float), sp.pop), sp).values())
                        for _ in range(n_null)])
        k = f"bridges_{TAU}"; i = list(counts_from_field(f, sp)).index(k)
        r |= {"disease": disease, "year": y, "cases": float(c.sum()),
              "incidence": 1e5 * c.sum() / sp.pop.sum(), "municipalities": int((c > 0).sum()),
              "weeks": int(np.flatnonzero(X[y].sum(0))[-1]) + 1,
              "null_perm_mean": perm[:, i].mean(), "null_perm_sd": perm[:, i].std(),
              "null_hom_mean": hom[:, i].mean(), "null_hom_sd": hom[:, i].std()}
        r["z_vs_perm"] = (r[k] - r["null_perm_mean"]) / r["null_perm_sd"]
        rows.append(r)
        b = mt.bridges(TAU); bridge_sets[y] = set(b.tolist())
        pk = mt.peaks(TAU); basin = mt.basins(TAU)
        node_rows.append(pd.DataFrame({"disease": disease, "year": y, "ibge": sp.ids, "f": f,
                                       "bridge_pers": np.where(mt.saddle_pers >= TAU, mt.saddle_pers, 0.0),
                                       "peak_pers": np.where(np.isin(np.arange(sp.n), pk), np.minimum(np.nan_to_num(mt.pers, posinf=9.0), 9.0), 0.0),
                                       "basin": sp.ids[basin]}))
    return pd.DataFrame(rows), bridge_sets, pd.concat(node_rows, ignore_index=True)


def counts_from_field(f, sp, taus=TAUS):
    mt = T.merge_tree(f, sp.nbrs)
    return {**{f"peaks_{t}": len(mt.peaks(t)) for t in taus}, **{f"bridges_{t}": len(mt.bridges(t)) for t in taus}}


def within_season(disease, sp, X, win=4):
    rows = []
    for y in sorted(X):
        last = int(np.flatnonzero(X[y].sum(0))[-1]) + 1
        for w in range(win, last + 1):
            c = X[y][:, w - win:w].sum(1)
            if c.sum() < 500:
                continue
            _, r = counts(c, sp, taus=(TAU,))
            rows.append({"disease": disease, "year": y, "week": w, "cases": float(c.sum()),
                         "incidence": 1e5 * c.sum() / sp.pop.sum(), "peaks": r[f"peaks_{TAU}"],
                         "bridges": r[f"bridges_{TAU}"], "field_sd": r["field_sd"]})
    return pd.DataFrame(rows)


def dilate(s, sp):
    out = set(s)
    for v in s:
        out.update(sp.nbrs[v].tolist())
    return out


def overlap(a: set, b: set, sp, rng, n_null=1000):
    """Share of set a lying on or next to set b, vs random sets the size of a."""
    if not a or not b:
        return {"n_a": len(a), "n_b": len(b), "obs": np.nan, "null": np.nan, "z": np.nan, "p": np.nan}
    bd = np.zeros(sp.n, bool); bd[list(dilate(b, sp))] = True
    obs = bd[list(a)].mean()
    null = np.array([bd[rng.choice(sp.n, len(a), replace=False)].mean() for _ in range(n_null)])
    return {"n_a": len(a), "n_b": len(b), "obs": obs, "null": null.mean(),
            "z": (obs - null.mean()) / null.std(), "p": float((null >= obs).mean())}


def mobility_validation(sp):
    """Do documented importations (SINAN) follow the radiation model?  (never used as input)"""
    from . import geo
    fl = geo.radiation_flows()
    pos = pd.Series(np.arange(sp.n), index=sp.ids)
    fl["trips"] = fl["p"] * sp.pop[pos[fl["src"]].to_numpy()]
    fl["gravity"] = sp.pop[pos[fl["src"]].to_numpy()] * sp.pop[pos[fl["dst"]].to_numpy()] / np.maximum(fl["km"], 1) ** 2
    rows = []
    for dis in ("dengue", "chikungunya"):
        imp = pd.read_parquet(DER / f"{dis}_flows.parquet")
        imp = imp[imp["src"].isin(sp.ids) & imp["dst"].isin(sp.ids)]
        agg = imp.groupby(["src", "dst"])["n"].sum().reset_index()
        m = fl.merge(agg, on=["src", "dst"], how="left").fillna({"n": 0})
        hop = pd.Series({(sp.ids[i], sp.ids[j]): 1 for i, nb in enumerate(sp.nbrs) for j in nb})
        contig = agg.set_index(["src", "dst"]).index.isin(hop.index)
        rows.append({"disease": dis, "import_pairs": len(agg), "imported_cases": int(agg["n"].sum()),
                     "share_cases_within_knn60": m["n"].sum() / agg["n"].sum(),
                     "share_cases_contiguous": agg.loc[contig, "n"].sum() / agg["n"].sum(),
                     "spearman_radiation": spearmanr(m["trips"], m["n"]).statistic,
                     "spearman_gravity": spearmanr(m["gravity"], m["n"]).statistic,
                     "top_decile_radiation_share": m.loc[m["trips"] >= m["trips"].quantile(.9), "n"].sum() / m["n"].sum(),
                     "top_decile_gravity_share": m.loc[m["gravity"] >= m["gravity"].quantile(.9), "n"].sum() / m["n"].sum()})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = Space(); rng = np.random.default_rng(7)
    ys, ws, nodes, sets = [], [], [], {}
    for dis in ("dengue", "chikungunya"):
        X = weekly_matrix(dis, sp)
        y, bs, nd = yearly(dis, sp, X); ys.append(y); nodes.append(nd); sets[dis] = bs
        ws.append(within_season(dis, sp, X))
        print(dis, "yearly done", flush=True)
    yearly_t = pd.concat(ys); yearly_t.to_csv(OUT / "yearly.csv", index=False)
    pd.concat(ws).to_csv(OUT / "within_season.csv", index=False)
    allnodes = pd.concat(nodes); allnodes.to_parquet(OUT / "nodes.parquet", index=False)

    # regime effect: features vs national burden (complete seasons only)
    reg = []
    for dis, g in yearly_t[yearly_t["weeks"] >= 52].groupby("disease"):
        for t in TAUS:
            for kind in ("peaks", "bridges"):
                s = spearmanr(g["incidence"], g[f"{kind}_{t}"])
                reg.append({"disease": dis, "tau": t, "kind": kind, "n_years": len(g), "rho": s.statistic, "p": s.pvalue})
    pd.DataFrame(reg).to_csv(OUT / "regime_correlation.csv", index=False)

    # recurrence: consecutive-year overlap, and same-year cross-disease overlap
    ov = []
    for dis, bs in sets.items():
        for y in sorted(bs):
            if y - 1 in bs:
                ov.append({"kind": f"{dis} t vs t-1", "year": y, **overlap(bs[y], bs[y - 1], sp, rng)})
    for y in sorted(sets["chikungunya"]):
        ov.append({"kind": "chikungunya vs dengue (same year)", "year": y,
                   **overlap(sets["chikungunya"][y], sets["dengue"][y], sp, rng)})
    pd.DataFrame(ov).to_csv(OUT / "bridge_overlap.csv", index=False)

    rec = (allnodes.assign(b=allnodes["bridge_pers"] > 0).groupby(["disease", "ibge"])
           .agg(years_bridge=("b", "sum"), mean_pers=("bridge_pers", "mean"), mean_f=("f", "mean")).reset_index())
    rec.to_csv(OUT / "bridge_recurrence.csv", index=False)
    mobility_validation(sp).to_csv(OUT / "mobility_validation.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
