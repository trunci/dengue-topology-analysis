"""Post hoc analyses F1–F4 for the dengue death score (PROTOCOL.md)."""
from __future__ import annotations
import json, pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from . import phenotypes as P, riskscore as R, scoreextra as SX
from .patients import ITEMS
from .panels import DER, ROOT
from .stats import logit_fit, FastAUC, boot_auc

OUT = ROOT / "results" / "final"
KNOTS = [1, 5, 15, 30, 45, 60, 75, 85]


def ncom(keys):
    return P.unpack(keys)[:, 14:21].sum(1)


def f1_f4():
    M = pickle.load(open(R.OUT / "dengue_death_models.pkl", "rb"))
    dv = R.cells("dengue", "dev"); cf = R.cells("dengue", "conf"); res = {}
    tr0 = R.agg(dv, "death", "cure"); tr = R.agg(dv[ncom(dv["key"].to_numpy()) < 5], "death", "cure")
    res["dev_excluded_records"] = int(tr0["n"].sum() - tr["n"].sum()); res["dev_excluded_deaths"] = int(tr0["pos"].sum() - tr["pos"].sum())
    lr = logit_fit(R.X_main(tr), tr["pos"], tr["neg"], C=1e6); coef = lr.coef_[0]
    unit = np.abs(coef)[np.abs(coef) >= 0.2].min(); pts = np.round(coef / unit).astype(int)
    g = tr[(tr["pos"] + tr["neg"]) > 0]
    glm = sm.GLM(g[["pos", "neg"]].to_numpy(), sm.add_constant(R.X_main(g)), family=sm.families.Binomial()).fit(); ci = glm.conf_int()
    tab = pd.DataFrame({"term": R.NAMES, "odds_ratio": np.exp(glm.params[1:]), "or_lo": np.exp(ci[1:, 0]), "or_hi": np.exp(ci[1:, 1]),
                        "points_cleaned": pts, "points_prespecified": M["pts"]})
    tab.to_csv(OUT / "F1_cleaned_score_table.csv", index=False)
    pickle.dump({"lr": lr, "pts": pts, "unit": unit}, open(OUT / "cleaned_models.pkl", "wb"))
    # F4 on the pre-specified development fit
    g0 = tr0[(tr0["pos"] + tr0["neg"]) > 0]
    glm0 = sm.GLM(g0[["pos", "neg"]].to_numpy(), sm.add_constant(R.X_main(g0)), family=sm.families.Binomial()).fit()
    lrchi = glm0.null_deviance - glm0.deviance; p = len(R.NAMES)
    res |= {"F4_parameters": p, "F4_dev_deaths": int(g0["pos"].sum()), "F4_events_per_parameter": float(g0["pos"].sum() / p),
            "F4_LR_chi2": float(lrchi), "F4_heuristic_shrinkage": float(1 - p / lrchi)}

    rows = []
    def val(sub, label):
        t = R.agg(sub, "death", "cure"); t = t[(t["pos"] + t["neg"]) > 0]; pos, neg = t["pos"].to_numpy(float), t["neg"].to_numpy(float)
        S = {"cleaned": R.X_main(t) @ pts, "prespecified": R.X_main(t) @ M["pts"]}
        pt, bs = boot_auc(S, pos, neg, 500, seed=7); dd = bs["cleaned"] - bs["prespecified"]
        lp = lr.decision_function(R.X_main(t)); cal = sm.GLM(np.column_stack([pos, neg]), sm.add_constant(lp), family=sm.families.Binomial()).fit()
        rows.append({"validation_set": label, "n": int(pos.sum() + neg.sum()), "deaths": int(pos.sum()), "auc_cleaned": pt["cleaned"],
                     "lo": np.percentile(bs["cleaned"], 2.5), "hi": np.percentile(bs["cleaned"], 97.5), "auc_prespecified": pt["prespecified"],
                     "diff": pt["cleaned"] - pt["prespecified"], "diff_lo": np.percentile(dd, 2.5), "diff_hi": np.percentile(dd, 97.5),
                     "slope_cleaned": cal.params[1], "obs_over_exp_cleaned": pos.sum() / (1 / (1 + np.exp(-lp)) * (pos + neg)).sum()})
    val(cf, "all validation patients"); val(cf[ncom(cf["key"].to_numpy()) < 5], "excluding ≥5 comorbidities ticked")
    for y, dy in cf.groupby("year"):
        val(dy, f"season {y}")
    v = pd.DataFrame(rows); v.to_csv(OUT / "F1_cleaned_score_validation.csv", index=False)
    t = R.agg(cf, "death", "cure"); t = t[(t["pos"] + t["neg"]) > 0]; sc = R.X_main(t) @ pts; n, D = (t["pos"] + t["neg"]).sum(), t["pos"].sum()
    cut = pd.DataFrame([{"cutoff": f"≥ {c}", "share_flagged": (t["pos"] + t["neg"])[sc >= c].sum() / n, "sensitivity": t["pos"][sc >= c].sum() / D,
                         "deaths_per_1000_flagged": 1000 * t["pos"][sc >= c].sum() / (t["pos"] + t["neg"])[sc >= c].sum()} for c in (2, 4, 6, 8, 10, 12, 15, 18)])
    cut.to_csv(OUT / "F1_cleaned_score_cutoffs.csv", index=False)
    pd.set_option("display.width", 220); print(tab.round(2).to_string(index=False)); print(v.round(4).to_string(index=False)); print(cut.round(4).to_string(index=False))
    return res


def f2():
    def load(years):
        out = []
        for y in years:
            d = pd.read_parquet(DER / f"patients_dengue_{y}.parquet", columns=ITEMS + ["age", "male", "evolucao"]); d = d[d["evolucao"].isin([1, 2])]
            bits = np.zeros(len(d), dtype=np.int64)
            for i, c in enumerate(ITEMS):
                bits |= d[c].to_numpy(np.int64) << i
            d = pd.DataFrame({"bits": bits, "age": d["age"].to_numpy(), "male": d["male"].to_numpy(), "pos": (d["evolucao"] == 2).to_numpy(int), "n": 1})
            out.append(d.groupby(["bits", "age", "male"], as_index=False).sum())
        return pd.concat(out).groupby(["bits", "age", "male"], as_index=False).sum()
    def X(d, spline):
        I = ((d["bits"].to_numpy()[:, None] >> np.arange(len(ITEMS))[None, :]) & 1).astype(float); a = d["age"].to_numpy(float)
        if spline:
            A = np.column_stack([a / 10] + [np.maximum(a - k, 0) / 10 for k in KNOTS])
        else:
            A = np.eye(7)[np.digitize(a, [5, 15, 30, 45, 60, 75])][:, [0, 1, 3, 4, 5, 6]]
        return np.column_stack([A, d["male"].to_numpy(float), I])
    tr, te = load(range(2015, 2022)), load(range(2022, 2027)); pos, neg = te["pos"].to_numpy(float), (te["n"] - te["pos"]).to_numpy(float); S = {}
    for name, sp in (("bands", False), ("spline", True)):
        m = logit_fit(X(tr, sp), tr["pos"], tr["n"] - tr["pos"], C=1e6); S[name] = np.round(m.decision_function(X(te, sp)), 3)
    pt, bs = boot_auc(S, pos, neg, 200, seed=9); dd = bs["spline"] - bs["bands"]
    r = {"F2_auc_age_bands": pt["bands"], "F2_auc_age_spline": pt["spline"], "F2_diff": pt["spline"] - pt["bands"],
         "F2_diff_lo": float(np.percentile(dd, 2.5)), "F2_diff_hi": float(np.percentile(dd, 97.5))}
    print(r); return r


def f3():
    M = pickle.load(open(R.OUT / "dengue_death_models.pkl", "rb"))
    d = SX.patient_scores("dengue", range(2022, 2027), M); d["known"] = d["evolucao"].isin([1, 2]).astype(int); d["region"] = d["uf"] // 10
    d["band"] = pd.cut(d["score"], [-np.inf, 1, 5, 9, 14, np.inf], labels=["≤1", "2–5", "6–9", "10–14", "≥15"]).astype(str)
    codes = d["evolucao"].value_counts().sort_index(); codes.to_csv(OUT / "F3_outcome_codes.csv")
    desc = pd.concat([d.groupby(c)["known"].agg(n="size", known_share="mean").reset_index().rename(columns={c: "level"}).assign(variable=c)
                      for c in ("year", "region", "band", "hosp", "classi", "age_band")])
    desc[["variable", "level", "n", "known_share"]].to_csv(OUT / "F3_missing_outcome_by_group.csv", index=False)
    auc = lambda s, pos, neg: FastAUC(np.asarray(s, float))(np.asarray(pos, float), np.asarray(neg, float))
    k = d[d["known"] == 1]; dead = (k["evolucao"] == 2).to_numpy(float)
    r = {"F3_share_without_outcome": float(1 - d["known"].mean()), "F3_auc_complete_case": auc(k["score"], dead, 1 - dead)}
    # inverse-probability weights for a known outcome
    cat = ["year", "region", "band", "hosp", "classi", "age_band", "male"]
    g = d.groupby(cat, as_index=False)["known"].agg(k="sum", n="size"); Xg = pd.get_dummies(g[cat].astype(str), drop_first=True).to_numpy(float)
    pm = logit_fit(Xg, g["k"], g["n"] - g["k"], C=10.0); g["pk"] = pm.predict_proba(Xg)[:, 1]
    k = k.merge(g[cat + ["pk"]], on=cat, how="left"); w = 1 / k["pk"].clip(lower=0.05).to_numpy(); dead = (k["evolucao"] == 2).to_numpy(float)
    r["F3_auc_ipw"] = auc(k["score"], w * dead, w * (1 - dead)); r["F3_ipw_weight_max"] = float(w.max())
    k4 = d[d["evolucao"].isin([1, 2, 4])]; dd = k4["evolucao"].isin([2, 4]).to_numpy(float)
    r["F3_deaths_under_investigation"] = int((d["evolucao"] == 4).sum()); r["F3_auc_code4_as_death"] = auc(k4["score"], dd, 1 - dd)
    # adverse scenario: unknown outcomes die at 2× the overall predicted rate, regardless of score
    u = d[d["known"] == 0]; rate = 2 * dead.mean(); t = pd.concat([pd.DataFrame({"s": k["score"], "pos": dead, "neg": 1 - dead}),
                                                                   pd.DataFrame({"s": u["score"], "pos": rate, "neg": 1 - rate})]).groupby("s").sum()
    r["F3_auc_adverse_scenario"] = auc(t.index.to_numpy(), t["pos"], t["neg"]); r["F3_adverse_extra_deaths"] = float(rate * len(u))
    print(codes.to_dict()); print(desc[["variable", "level", "n", "known_share"]].round(3).to_string(index=False)); print(r); return r


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = f1_f4() | f3() | f2()
    (OUT / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
