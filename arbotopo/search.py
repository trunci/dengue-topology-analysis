"""Pre-specified signal search. See results/search/PROTOCOL.md (written first)."""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, r2_score
from . import topology as T
from .features import Space, weekly_matrix, legacy_labels, TAU, EPIDEMIC, AT_RISK
from .predict import VOL, LEG, DROP
from .panels import DER, ROOT, RAW

OUT = ROOT / "results" / "search"
DEV, CONF = range(2017, 2023), range(2023, 2027)
SEEDS = (0, 1)


def fit(tr, te, cols, target, clf):
    p = np.zeros(len(te))
    for s in SEEDS:
        m = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            min_samples_leaf=min(40, max(5, len(tr) // 50)), random_state=s)
        m.fit(tr[cols], tr[target])
        p += m.predict_proba(te[cols])[:, 1] if clf else m.predict(te[cols])
    return p / len(SEEDS)


def evaluate(name, d, target, base, extra, clf, years, n_boot=1000, seed=0):
    """Forward-chaining; returns per-season metrics and bootstrap CI of the mean improvement."""
    metric = roc_auc_score if clf else r2_score
    rng = np.random.default_rng(seed)
    per, packs = [], []
    for t in years:
        tr, te = d[d["year"] < t], d[d["year"] == t]
        if len(te) == 0 or tr["year"].nunique() < 3 or (clf and (te[target].nunique() < 2 or tr[target].sum() < 30)):
            continue
        y = te[target].to_numpy()
        pa, pb = fit(tr, te, base, target, clf), fit(tr, te, base + extra, target, clf)
        per.append({"year": t, "n": len(te), "a": metric(y, pa), "b": metric(y, pb)})
        packs.append((y, pa, pb))
    per = pd.DataFrame(per)
    if per.empty:
        return {"test": name, "seasons": 0}, per
    per["d"] = per["b"] - per["a"]
    bs = []
    for _ in range(n_boot):
        ds = []
        for y, pa, pb in packs:
            i = rng.integers(0, len(y), len(y))
            if clf and len(np.unique(y[i])) < 2:
                continue
            ds.append(metric(y[i], pb[i]) - metric(y[i], pa[i]))
        bs.append(np.mean(ds))
    bs = np.array(bs)
    return ({"test": name, "seasons": len(per), "base": per["a"].mean(), "with_topology": per["b"].mean(),
             "delta": per["d"].mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
             "p_boot": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
             "seasons_improved": int((per["d"] > 0).sum())}, per.assign(test=name))


def topo_cols(cols, prefix="t_"):
    return [c for c in cols if c.startswith(prefix) and not c.endswith(DROP)]


def tests(years):
    sp = Space()
    X = weekly_matrix("dengue", sp)
    F = pd.read_parquet(DER / "features_dengue.parquet")
    tc = topo_cols(F.columns)
    pos = pd.Series(np.arange(sp.n), index=sp.ids)

    for W in (4, 6, 10, 12):                                             # S1
        d = F[(F["W"] == W) & F["at_risk"]]
        yield evaluate(f"S1 take-off, week {W}, 12-week horizon", d, "y_takeoff", VOL, tc, True, years)

    d8 = F[F["W"] == 8].copy()                                           # S2
    for Hh in (4, 8):
        late = np.concatenate([X[y][pos[g["ibge"]].to_numpy(), 8:8 + Hh].sum(1) for y, g in d8.groupby("year", sort=False)])
        d8[f"y_h{Hh}"] = ((1e5 * late / d8["pop"].to_numpy() >= EPIDEMIC * Hh / 12) & (late >= 5)).astype(int)
        yield evaluate(f"S2 take-off, week 8, {Hh}-week horizon", d8[d8["at_risk"]], f"y_h{Hh}", VOL, tc, True, years)

    d = F[F["at_risk"]]                                                  # S3
    yield evaluate("S3 rolling origin, weeks 4-12 pooled", d, "y_takeoff", VOL + ["W"], tc, True, years)

    rows = []                                                            # S4
    for y in sorted(X):
        if y - 1 not in X or X[y].sum(0)[51] == 0:
            continue
        prev = T.node_features(X[y - 1].sum(1), sp.pop, sp.nbrs, TAU).add_prefix("t_")
        vol = pd.DataFrame({"f_prev": prev["t_f"], "lag1_prev": sp.W1 @ prev["t_f"].to_numpy(),
                            "lag2_prev": sp.W2 @ prev["t_f"].to_numpy(),
                            "mob_prev": np.log10(1 + sp.M @ (1e5 * X[y - 1].sum(1) / sp.pop))})
        for k in (2, 3):
            vol[f"f_prev{k}"] = T.field(X[y - k].sum(1), sp.pop) if y - k in X else np.nan
        inc = 1e5 * X[y].sum(1) / sp.pop
        rows.append(pd.concat([pd.DataFrame({"year": y, "ibge": sp.ids, "y_epi": (inc >= EPIDEMIC).astype(int)}),
                               sp.static[["log_pop", "log_density", "x", "y"]], vol,
                               prev.drop(columns=["t_f", "t_n_bridges", "t_n_peaks"]), legacy_labels("dengue", y - 1, sp)], axis=1))
    A = pd.concat(rows, ignore_index=True)
    avol = ["f_prev", "lag1_prev", "lag2_prev", "mob_prev", "f_prev2", "f_prev3", "log_pop", "log_density", "x", "y"]
    yield evaluate("S4a next-season epidemic, persistence topology", A, "y_epi", avol, topo_cols(A.columns), True, years)
    yield evaluate("S4b next-season epidemic, legacy DMT labels", A, "y_epi", avol, LEG, True, years)

    reg = {int(str(m["id"])[:6]): m["regiao-imediata"]["id"] for m in json.loads((RAW / "ibge_municipios.json").read_text())
           if m.get("regiao-imediata")}                                  # S5
    d8 = F[F["W"] == 8].copy()
    d8["region"] = d8["ibge"].map(reg)
    d8 = d8[d8["region"].notna()]
    d8["early"] = 10 ** d8["log_cases"] - 1
    d8["prev_cases"] = (10 ** d8["prev_late"] - 1) * d8["pop"] / 1e5
    d8["pk_pers"] = d8["t_is_peak"] * d8["t_depth"].where(d8["t_is_peak"] == 0, 0)
    def agg(g):
        p = g["pop"].sum(); inc = 1e5 * g["early"] / g["pop"]
        s = np.sort(inc.to_numpy()); n = len(s)
        gini = (2 * (np.arange(1, n + 1) * s).sum() / (n * s.sum()) - (n + 1) / n) if s.sum() > 0 else 0.0
        return pd.Series({
            "y_reg": np.log10(1 + 1e5 * g["late_cases"].sum() / p),
            "r_f": np.log10(1 + 1e5 * g["early"].sum() / p), "r_logpop": np.log10(p), "r_n": n,
            "r_prev": np.log10(1 + 1e5 * g["prev_cases"].sum() / p), "r_fprev": np.average(g["f_prev"], weights=g["pop"]),
            "r_growth": np.average(g["growth"], weights=g["pop"]), "r_lag": g["lag2"].mean(),
            "r_mob": g["mob_exposure"].mean(), "r_x": g["x"].mean(), "r_y": g["y"].mean(),
            "r_share_affected": (g["early"] > 0).mean(), "r_gini": gini, "r_sd_f": g["f"].std(),
            "rt_peaks": g["t_is_peak"].sum(), "rt_peaks_per_muni": g["t_is_peak"].mean(),
            "rt_bridges": g["t_is_bridge"].sum(), "rt_bridge_pers": g["t_bridge_pers"].sum(),
            "rt_stability": g["t_bridge_stability"].mean(), "rt_depth": g["t_depth"].mean(),
            "rt_basins": g["t_basin_peak_f"].nunique(), "rt_frontier": g["t_frontier"].mean(),
            "rt_d_bridge": g["t_d_bridge"].mean(), "rt_d_peak": g["t_d_peak"].mean()})
    R = d8.groupby(["year", "region"]).apply(agg, include_groups=False).reset_index()
    rb = [c for c in R.columns if c.startswith("r_")]
    yield evaluate("S5 region-level incidence, weeks 9-20", R, "y_reg", rb, [c for c in R.columns if c.startswith("rt_")], False, years)

    d = F[(F["W"] == 8) & F["at_risk"] & F["uf"].isin([41, 42, 43])]     # S6
    yield evaluate("S6 take-off, week 8, southern expansion zone", d, "y_takeoff", VOL, tc, True, years)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


if __name__ == "__main__":
    phase = sys.argv[1]
    years = DEV if phase == "dev" else CONF
    only = set(sys.argv[2:])
    res, per = [], []
    for r, p in tests(years):
        if only and not any(r["test"].startswith(o) for o in only):
            continue
        res.append(r); per.append(p); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    res = pd.DataFrame(res)
    if phase == "dev":
        res["p_holm"] = holm(res["p_boot"].fillna(1.0))
        res["pass"] = (res["delta"] > 0) & (res["lo"] > 0) & (res["p_holm"] < 0.05) & (res["seasons_improved"] >= 5)
    else:
        res["confirmed"] = (res["delta"] > 0) & (res["lo"] > 0)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"{phase}_results.csv", index=False)
    pd.concat(per).to_csv(OUT / f"{phase}_per_season.csv", index=False)
