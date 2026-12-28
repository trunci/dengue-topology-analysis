"""Run the phenotype protocol: `dev` (tune by stability, freeze) then `conf` (one run)."""
from __future__ import annotations
import json, pickle, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from . import phenotypes as P
from .panels import DER, ROOT
from .stats import logit_fit, boot_auc

OUT = ROOT / "results" / "phenotypes"
GRID = [(n, g) for n in (8, 12, 16) for g in (0.3, 0.5)]
WINDOWS = {"dengue": (range(2015, 2022), range(2022, 2027)), "chikungunya": (range(2017, 2022), range(2022, 2027))}
OUTCOMES = {"death": ("death", "cure"), "severe": ("severe", "nonsevere"), "hosp": ("hosp", "nohosp")}
B_STAB, B_CI = 10, 500
METHODS = ("mapper", "lca", "kmeans")


def cells(disease, phase):
    p = DER / f"cells_{disease}_{phase}.parquet"
    if not p.exists():
        P.load(disease, WINDOWS[disease][phase == "conf"]).to_parquet(p)
    return pd.read_parquet(p)


def stability(build, keys, w, ref, rng, B=B_STAB):
    out = []
    for _ in range(B):
        wb = rng.multinomial(int(w.sum()), w / w.sum()).astype(float)
        m = wb > 0
        out.append(P.weighted_ari(ref, build(keys[m], wb[m], keys), w))
    return float(np.mean(out)), float(np.std(out))


def dev(disease):
    d = cells(disease, "dev")
    prof = d.groupby("key")["n"].sum()
    keys, w = prof.index.to_numpy(), prof.to_numpy(float)
    rng = np.random.default_rng(11)
    L = P.lens_fit(P.unpack(keys), w)

    def build_mapper(n, g):
        def f(k, ww, target):
            Lb = P.lens_fit(P.unpack(k), ww)
            lab, _, _ = P.mapper(k, ww, Lb, n, g)
            return P.assign_new(k, lab, target)
        return f
    grid = []
    for n, g in GRID:
        lab, G, _ = P.mapper(keys, w, L, n, g)
        share = pd.Series(w).groupby(lab).sum() / w.sum()
        row = {"n_int": n, "overlap": g, "K": int(share.size), "largest": float(share.max()),
               "nodes": G.number_of_nodes(), "edges": G.number_of_edges()}
        row["eligible"] = row["K"] >= 4 and row["largest"] <= 0.6
        row["ari"], row["ari_sd"] = stability(build_mapper(n, g), keys, w, lab, rng) if row["eligible"] else (np.nan, np.nan)
        grid.append(row); print(row, flush=True)
    grid = pd.DataFrame(grid); grid.to_csv(OUT / f"{disease}_grid.csv", index=False)
    best = grid[grid["eligible"]].sort_values("ari", ascending=False).iloc[0]
    n, g = int(best["n_int"]), float(best["overlap"])
    lab, G, comm_of = P.mapper(keys, w, L, n, g)
    K = int(lab.max() + 1)

    lm = P.lca(keys, w, K); lca_lab = P.lca_assign(lm, keys)
    km = P.kmeans_fit(keys, w, K, L); km_lab = P.kmeans_assign(km, keys, L)
    def b_lca(k, ww, target):
        return P.lca_assign(P.lca(k, ww, K, n_init=2), target)
    def b_km(k, ww, target):
        Lb = P.lens_fit(P.unpack(k), ww)
        return P.kmeans_assign(P.kmeans_fit(k, ww, K, Lb), target, Lb)
    stab = {"mapper": (float(best["ari"]), float(best["ari_sd"])),
            "lca": stability(b_lca, keys, w, lca_lab, rng), "kmeans": stability(b_km, keys, w, km_lab, rng)}
    frozen = {"disease": disease, "n_int": n, "overlap": g, "K": K, "stability_ari": stab,
              "ari_mapper_vs_lca": P.weighted_ari(lab, lca_lab, w), "ari_mapper_vs_kmeans": P.weighted_ari(lab, km_lab, w),
              "lens_explained": L["explained"].tolist(), "profiles": len(keys), "patients": float(w.sum())}
    (OUT / f"{disease}_frozen.json").write_text(json.dumps(frozen, indent=2))
    pd.DataFrame({"key": keys, "w": w, "mapper": lab, "lca": lca_lab, "kmeans": km_lab}).to_parquet(OUT / f"{disease}_profiles.parquet", index=False)
    pickle.dump({"L": L, "lca": lm, "kmeans": km, "graph": G, "comm_of": comm_of}, open(OUT / f"{disease}_models.pkl", "wb"))
    print(json.dumps(frozen, indent=1))


# ------------------------------------------------------------ evaluation -----
def labelled(disease, phase):
    d = cells(disease, phase)
    ref = pd.read_parquet(OUT / f"{disease}_profiles.parquet")
    M = pickle.load(open(OUT / f"{disease}_models.pkl", "rb"))
    ukeys = d["key"].unique()
    lab = pd.DataFrame({"key": ukeys,
                        "mapper": P.assign_new(ref["key"].to_numpy(), ref["mapper"].to_numpy(), ukeys),
                        "lca": P.lca_assign(M["lca"], ukeys),
                        "kmeans": P.kmeans_assign(M["kmeans"], ukeys, M["L"])})
    d = d.merge(lab, on="key")
    V = P.unpack(d["key"].to_numpy())
    d["band"] = V[:, P.NI].astype(int); d["n_com"] = V[:, 14:21].sum(1); d["n_sym"] = V[:, :14].sum(1)
    d["seen"] = d["key"].isin(ref["key"])
    return d


def design(d, pheno=None, K=None, raw=False):
    if raw:
        return np.column_stack([P.unpack(d["key"].to_numpy()), d["male"]])
    X = [np.eye(P.NB)[d["band"]][:, 1:], d[["male"]].to_numpy(float), np.minimum(d["n_com"].to_numpy(), 3)[:, None]]
    if pheno:
        X.append(np.eye(K)[d[pheno]][:, 1:])
    return np.column_stack(X)


def expand(X, pos, neg):
    return np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], np.r_[pos, neg]


def auc(score, pos, neg):
    return roc_auc_score(np.r_[np.ones(len(score)), np.zeros(len(score))], np.r_[score, score], sample_weight=np.r_[pos, neg])


def evaluate(disease, outcome, tr, te, K, tag):
    pc, nc = OUTCOMES[outcome]
    agg = lambda d: d.groupby(["key", "male", "band", "n_com", *METHODS], as_index=False)[[pc, nc, "n"]].sum()
    tr, te = agg(tr), agg(te)
    tr, te = tr[(tr[pc] + tr[nc]) > 0], te[(te[pc] + te[nc]) > 0]
    scores = {}
    def logit(name, **kw):
        m = logit_fit(design(tr, **kw), tr[pc].to_numpy(), tr[nc].to_numpy())
        scores[name] = m.decision_function(design(te, **kw))
    logit("simple")
    for meth in METHODS:
        logit(f"simple+{meth}", pheno=meth, K=K)
        rate = (tr.groupby(meth)[pc].sum() + 0.5) / (tr.groupby(meth)[[pc, nc]].sum().sum(1) + 1.0)
        scores[f"{meth} label only"] = te[meth].map(rate).fillna(rate.mean()).to_numpy()
    Xa, ya, wa = expand(design(tr, raw=True), tr[pc].to_numpy(), tr[nc].to_numpy()); keep = wa > 0
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    gb.fit(Xa[keep], ya[keep], sample_weight=wa[keep])
    scores["ceiling (boosting, raw inputs)"] = gb.predict_proba(design(te, raw=True))[:, 1]

    pos, neg = te[pc].to_numpy(float), te[nc].to_numpy(float)
    point, boot = boot_auc(scores, pos, neg, B_CI, seed=3)
    auc = lambda s, *_: point[next(k for k, v in scores.items() if v is s)]
    rows = [{"model": k, "auc": point[k], "lo": np.percentile(boot[k], 2.5), "hi": np.percentile(boot[k], 97.5)} for k in scores]
    def diff(a, b):
        dd = boot[a] - boot[b]
        return {"contrast": f"{a} minus {b}", "delta": auc(scores[a], pos, neg) - auc(scores[b], pos, neg),
                "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5)}
    diffs = [diff(f"simple+{m}", "simple") for m in METHODS] + \
            [diff("mapper label only", "lca label only"), diff("mapper label only", "kmeans label only"),
             diff("simple+mapper", "simple+lca"), diff("simple+mapper", "simple+kmeans"),
             diff("ceiling (boosting, raw inputs)", "simple+mapper")]
    a = pd.DataFrame(rows); b = pd.DataFrame(diffs)
    for t in (a, b):
        t.insert(0, "outcome", outcome); t.insert(0, "phase", tag); t.insert(0, "disease", disease)
    return a, b


def odds_ratios(disease, outcome, te, K, tag):
    """Adjusted OR of each Mapper phenotype vs the largest (phenotype 0), fitted on `te`."""
    pc, nc = OUTCOMES[outcome]
    g = te.groupby(["band", "male", "n_com", "mapper"], as_index=False)[[pc, nc, "n"]].sum()
    g = g[(g[pc] + g[nc]) > 0]
    X = sm.add_constant(design(g, pheno="mapper", K=K))
    r = sm.GLM(g[[pc, nc]].to_numpy(), X, family=sm.families.Binomial()).fit()
    off = X.shape[1] - (K - 1)
    ci = r.conf_int()
    tot = te.groupby("mapper")[[pc, nc, "n"]].sum().astype(float)
    rows = [{"phenotype": 0, "or": 1.0, "or_lo": 1.0, "or_hi": 1.0}]
    for k in range(1, K):
        rows.append({"phenotype": k, "or": np.exp(r.params[off + k - 1]), "or_lo": np.exp(ci[off + k - 1, 0]), "or_hi": np.exp(ci[off + k - 1, 1])})
    t = pd.DataFrame(rows).set_index("phenotype")
    t["share"] = tot["n"] / tot["n"].sum(); t["events"] = tot[pc]; t["risk_per_1000"] = 1000 * tot[pc] / (tot[pc] + tot[nc])
    t = t.reset_index(); t.insert(0, "outcome", outcome); t.insert(0, "phase", tag); t.insert(0, "disease", disease)
    return t


def describe(disease, d, K):
    """Clinical description of each Mapper phenotype (item prevalence, age)."""
    V = P.unpack(d["key"].to_numpy()); w = d["n"].to_numpy(float)
    rows = []
    for k in range(K):
        m = (d["mapper"] == k).to_numpy()
        r = {"phenotype": k, "patients": w[m].sum(), "share": w[m].sum() / w.sum(), "male": np.average(d["male"][m], weights=w[m])}
        r |= {c: np.average(V[m, i], weights=w[m]) for i, c in enumerate(P.ITEMS)}
        r |= {f"age_band_{b}": np.average(V[m, P.NI] == b, weights=w[m]) for b in range(P.NB)}
        rows.append(r)
    return pd.DataFrame(rows)


def run_eval(disease, phase):
    fr = json.loads((OUT / f"{disease}_frozen.json").read_text()); K = fr["K"]
    tr = labelled(disease, "dev")
    te = tr if phase == "dev" else labelled(disease, "conf")
    A, Bd, O = [], [], []
    for oc in OUTCOMES:
        if te[OUTCOMES[oc][0]].sum() < 50:
            continue
        a, b = evaluate(disease, oc, tr, te, K, phase); A.append(a); Bd.append(b)
        O.append(odds_ratios(disease, oc, te, K, phase))
    A, Bd, O = pd.concat(A), pd.concat(Bd), pd.concat(O)
    A.to_csv(OUT / f"{disease}_{phase}_auc.csv", index=False); Bd.to_csv(OUT / f"{disease}_{phase}_contrasts.csv", index=False)
    O.to_csv(OUT / f"{disease}_{phase}_odds_ratios.csv", index=False)
    describe(disease, te, K).to_csv(OUT / f"{disease}_{phase}_description.csv", index=False)
    if phase == "conf":      # E1
        od = pd.read_csv(OUT / f"{disease}_dev_odds_ratios.csv")
        e1 = []
        for oc in O["outcome"].unique():
            x, y = od[od.outcome == oc].set_index("phenotype"), O[O.outcome == oc].set_index("phenotype")
            j = x.index.intersection(y.index)
            e1.append({"disease": disease, "outcome": oc, "K": len(j),
                       "rho_risk": spearmanr(x.loc[j, "risk_per_1000"], y.loc[j, "risk_per_1000"]).statistic,
                       "rho_share": spearmanr(x.loc[j, "share"], y.loc[j, "share"]).statistic,
                       "unseen_profile_share": float(te.loc[~te["seen"], "n"].sum() / te["n"].sum())})
        pd.DataFrame(e1).to_csv(OUT / f"{disease}_E1.csv", index=False); print(pd.DataFrame(e1).round(3).to_string(index=False))
    pd.set_option("display.width", 220)
    print(A[A.outcome == "death"].round(4).to_string(index=False)); print(Bd.round(4).to_string(index=False))


if __name__ == "__main__":
    phase, disease = sys.argv[1], sys.argv[2]
    if phase == "dev":
        dev(disease)
    run_eval(disease, "dev" if phase == "evaldev" else phase)
