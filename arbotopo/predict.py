"""Out-of-sample prediction: do topological features add skill beyond case volume?

Forward-chaining evaluation: the model for season t is trained only on seasons < t.
Two tasks, both using only data up to week W of season t:
  takeoff — among municipalities not yet affected, which reach epidemic incidence
            in weeks W+1..W+12?                                   (classification)
  late    — log incidence in weeks W+1..W+12, all municipalities.  (regression)
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, r2_score
from scipy.stats import spearmanr
from .panels import DER, ROOT

OUT = ROOT / "results" / "prediction"
MIN_TRAIN_YEARS = 3
SEEDS = (0, 1, 2)
VOL = ["f", "log_cases", "lag1", "lag2", "mob_exposure", "growth", "lag1_growth", "f_prev",
       "lag1_prev", "f_hist", "prev_late", "log_pop", "log_density", "x", "y"]
CEN = ["mob_betweenness", "mob_pagerank", "mob_instrength", "contig_degree"]
LEG = ["legacy_saddle_prev", "legacy_max_prev", "legacy_hub_prev"]
DROP = ("n_bridges", "n_peaks")


def feature_sets(cols, cross: bool) -> dict[str, list[str]]:
    topo = [c for c in cols if c.startswith("t_") and not c.endswith(DROP)]
    s = {"own incidence only": ["f"], "volume": VOL, "volume + centrality": VOL + CEN,
         "volume + legacy DMT": VOL + LEG, "volume + topology": VOL + topo,
         "volume + centrality + topology": VOL + CEN + topo, "topology only": topo}
    if cross:
        dgv = ["dg_" + c for c in VOL[:11]]
        dgt = [c for c in cols if c.startswith("dg_t_") and not c.endswith(DROP)]
        s = {"volume": VOL, "volume + topology": VOL + topo,
             "volume + dengue volume": VOL + dgv,
             "volume + dengue volume + dengue topology": VOL + dgv + dgt,
             "all": VOL + topo + dgv + dgt}
    return s


def fit_predict(train, test, cols, target, clf: bool):
    p = np.zeros(len(test))
    for seed in SEEDS:
        kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                  min_samples_leaf=40, random_state=seed)
        m = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(**kw)
        m.fit(train[cols], train[target])
        p += m.predict_proba(test[cols])[:, 1] if clf else m.predict(test[cols])
    return p / len(SEEDS)


def recall_at(y, p, frac=0.05):
    k = max(int(len(y) * frac), 1)
    return y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1)


def run(disease: str, W: int = 8, subset: str = "at_risk", tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(DER / f"features_{disease}.parquet")
    d = d[d["W"] == W].reset_index(drop=True)
    cross = "dg_f" in d.columns
    sets = feature_sets(d.columns, cross)
    years = sorted(d["year"].unique())
    preds, rows = [], []
    for t in years[MIN_TRAIN_YEARS:]:
        tr, te = d[d["year"] < t], d[d["year"] == t]
        trc, tec = tr[tr[subset]], te[te[subset]]
        out = te[["year", "ibge", "pop", subset, "y_takeoff", "y_late"]].copy()
        for name, cols in sets.items():
            if tec["y_takeoff"].nunique() == 2 and trc["y_takeoff"].sum() >= 30:
                pc = fit_predict(trc, tec, cols, "y_takeoff", True)
                out.loc[tec.index, "p_takeoff|" + name] = pc
                yv = tec["y_takeoff"].to_numpy()
                rows.append({"task": "takeoff", "year": t, "set": name, "n": len(tec), "events": int(yv.sum()),
                             "auc": roc_auc_score(yv, pc), "ap": average_precision_score(yv, pc),
                             "brier": brier_score_loss(yv, pc), "recall_top5": recall_at(yv, pc)})
            pr = fit_predict(tr, te, cols, "y_late", False)
            out["p_late|" + name] = pr
            rows.append({"task": "late", "year": t, "set": name, "n": len(te),
                         "r2": r2_score(te["y_late"], pr), "spearman": spearmanr(te["y_late"], pr).statistic,
                         "mae": float(np.mean(np.abs(te["y_late"] - pr)))})
        preds.append(out)
        print(disease, W, t, "ok", flush=True)
    m, p = pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
    m.insert(0, "disease", disease); m.insert(1, "W", W); m.insert(2, "subset", subset)
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT / f"metrics_{disease}_W{W}{tag}.csv", index=False)
    p.to_parquet(OUT / f"preds_{disease}_W{W}{tag}.parquet", index=False)
    return m, p


def paired_bootstrap(p: pd.DataFrame, a: str, b: str, n_boot: int = 1000, seed: int = 0, subset="at_risk") -> dict:
    """Δ(b − a) pooled over test seasons; resampling municipalities within season."""
    rng = np.random.default_rng(seed)
    q = p[p[subset] & p["p_takeoff|" + a].notna()]
    groups = [g for _, g in q.groupby("year")]
    def stat(gs):
        y = np.concatenate([g["y_takeoff"].to_numpy() for g in gs])
        out = {}
        for k in (a, b):
            s = np.concatenate([g["p_takeoff|" + k].to_numpy() for g in gs])
            out[k] = (roc_auc_score(y, s), average_precision_score(y, s), recall_at(y, s))
        return np.array(out[b]) - np.array(out[a]), out
    obs, lv = stat(groups)
    bs = []
    for _ in range(n_boot):
        gs = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups]
        try:
            bs.append(stat(gs)[0])
        except ValueError:
            continue
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    res = {"a": a, "b": b}
    for i, k in enumerate(("auc", "ap", "recall_top5")):
        res |= {f"{k}_a": lv[a][i], f"{k}_b": lv[b][i], f"d_{k}": obs[i], f"d_{k}_lo": lo[i], f"d_{k}_hi": hi[i],
                f"d_{k}_p": float(2 * min((bs[:, i] <= 0).mean(), (bs[:, i] >= 0).mean()))}
    return res


if __name__ == "__main__":
    disease = sys.argv[1]
    Ws = [int(x) for x in sys.argv[2:]] or [8]
    for W in Ws:
        m, p = run(disease, W)
        s = m.groupby(["task", "set"]).mean(numeric_only=True).drop(columns=["W", "year", "n"]).round(4)
        print(s.to_string())
        base = "volume"
        comp = [k for k in m["set"].unique() if k not in (base, "own incidence only", "topology only")]
        bt = pd.DataFrame([paired_bootstrap(p, base, k) for k in comp])
        bt.insert(0, "disease", disease); bt.insert(1, "W", W)
        bt.to_csv(OUT / f"paired_{disease}_W{W}.csv", index=False)
        print(bt[["b", "auc_a", "auc_b", "d_auc", "d_auc_lo", "d_auc_hi", "ap_a", "ap_b", "d_ap", "d_ap_lo", "d_ap_hi", "d_recall_top5", "d_recall_top5_lo", "d_recall_top5_hi"]].round(4).to_string(index=False))
