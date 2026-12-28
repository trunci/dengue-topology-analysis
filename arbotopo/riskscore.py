"""A2 — prognostic score for death at notification: development and temporal validation."""
from __future__ import annotations
import json, pickle, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from . import phenotypes as P
from .patients import ITEMS
from .panels import DER, ROOT
from .stats import logit_fit, FastAUC, boot_auc

OUT = ROOT / "results" / "riskscore"
WIN = {"dengue": (range(2015, 2022), range(2022, 2027)), "chikungunya": (range(2017, 2022), range(2022, 2027))}
BANDS = ["0-4", "5-14", "15-29", "30-44", "45-59", "60-74", "75+"]
NAMES = [f"age {b}" for b in BANDS[:2] + BANDS[3:]] + ["male"] + ITEMS      # reference age band: 15-29
B = 500


def cells(disease, phase):
    """(key, male, year, early) cells with outcome counts; early = notified ≤ 3 days after onset."""
    p = DER / f"score_cells_{disease}_{phase}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    out = []
    for y in WIN[disease][phase == "conf"]:
        f = DER / f"patients_{disease}_{y}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        if d.empty:
            continue
        bits = np.zeros(len(d), dtype=np.int64)
        for i, c in enumerate(ITEMS):
            bits |= d[c].to_numpy(np.int64) << i
        d["key"] = bits * 8 + d["age_band"].to_numpy(np.int64)
        d["early"] = d["delay"].between(0, 3).astype(np.int8)
        d["death"] = (d["evolucao"] == 2).astype(np.int32); d["cure"] = (d["evolucao"] == 1).astype(np.int32)
        d["severe"] = (d["classi"] == 12).astype(np.int32); d["nonsevere"] = d["classi"].isin([10, 11]).astype(np.int32)
        d["n"] = 1
        g = d.groupby(["key", "male", "early"], as_index=False)[["n", "death", "cure", "severe", "nonsevere"]].sum()
        g["year"] = y; out.append(g)
    out = pd.concat(out, ignore_index=True); out.to_parquet(p, index=False)
    return out


def X_main(d):
    V = P.unpack(d["key"].to_numpy()); band = V[:, P.NI].astype(int)
    A = np.eye(P.NB)[band][:, [0, 1, 3, 4, 5, 6]]
    return np.column_stack([A, d["male"].to_numpy(float), V[:, :P.NI]])


def X_simple(d):
    V = P.unpack(d["key"].to_numpy()); band = V[:, P.NI].astype(int)
    return np.column_stack([np.eye(P.NB)[band][:, [0, 1, 3, 4, 5, 6]], d["male"].to_numpy(float), np.minimum(V[:, 14:21].sum(1), 3)])


def X_raw(d):
    return np.column_stack([P.unpack(d["key"].to_numpy()), d["male"].to_numpy(float)])


def wfit(model, X, pos, neg):
    Xa = np.vstack([X, X]); ya = np.r_[np.ones(len(X)), np.zeros(len(X))]; wa = np.r_[pos, neg].astype(float); k = wa > 0
    return model.fit(Xa[k], ya[k], sample_weight=wa[k])


def auc(s, pos, neg):
    return FastAUC(s)(np.asarray(pos, float), np.asarray(neg, float))


def agg(d, pc, nc, by=("key", "male")):
    g = d.groupby(list(by), as_index=False)[[pc, nc, "n"]].sum()
    return g.rename(columns={pc: "pos", nc: "neg"})


def develop(disease, pc="death", nc="cure"):
    OUT.mkdir(parents=True, exist_ok=True)
    tr = agg(cells(disease, "dev"), pc, nc)
    lr = logit_fit(X_main(tr), tr["pos"], tr["neg"], C=1e6)
    coef = lr.coef_[0]
    unit = np.abs(coef)[np.abs(coef) >= 0.2].min()
    pts = np.round(coef / unit).astype(int)
    simple = logit_fit(X_simple(tr), tr["pos"], tr["neg"], C=1e6)
    gb = wfit(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                             min_samples_leaf=50, random_state=0), X_raw(tr), tr["pos"], tr["neg"])
    # standard errors from a grouped binomial GLM (same model)
    g = tr[(tr["pos"] + tr["neg"]) > 0]
    glm = sm.GLM(g[["pos", "neg"]].to_numpy(), sm.add_constant(X_main(g)), family=sm.families.Binomial()).fit()
    ci = glm.conf_int()
    tab = pd.DataFrame({"term": NAMES, "coef": coef, "odds_ratio": np.exp(glm.params[1:]), "or_lo": np.exp(ci[1:, 0]),
                        "or_hi": np.exp(ci[1:, 1]), "points": pts})
    V = P.unpack(tr["key"].to_numpy())
    tab["prevalence"] = [np.nan] * 6 + [np.average(tr["male"], weights=tr["n"])] + [np.average(V[:, i], weights=tr["n"]) for i in range(P.NI)]
    tab.to_csv(OUT / f"{disease}_{pc}_score_table.csv", index=False)
    pickle.dump({"lr": lr, "simple": simple, "gb": gb, "pts": pts, "unit": unit, "outcome": (pc, nc),
                 "dev_n": int(tr["n"].sum()), "dev_events": int(tr["pos"].sum())}, open(OUT / f"{disease}_{pc}_models.pkl", "wb"))
    pd.set_option("display.width", 200); print(tab.round(3).to_string(index=False)); print("unit", round(unit, 3))


def scores(M, d):
    return {"integer score": X_main(d) @ M["pts"], "logistic (main effects)": M["lr"].decision_function(X_main(d)),
            "simple (age, sex, comorbidity count)": M["simple"].decision_function(X_simple(d)),
            "boosting (same inputs)": M["gb"].predict_proba(X_raw(d))[:, 1]}


def validate(disease, pc="death", nc="cure", source=None, tag="conf"):
    """Validate the models developed on `source` (default: same disease) in `disease` confirmation seasons."""
    M = pickle.load(open(OUT / f"{source or disease}_{pc}_models.pkl", "rb"))
    raw = cells(disease, "conf")
    rng = np.random.default_rng(5)
    name = f"{disease}_{pc}_{tag}"

    def block(d, label, boot=True):
        g = agg(d, pc, nc); g = g[(g["pos"] + g["neg"]) > 0]
        S = scores(M, g); pos, neg = g["pos"].to_numpy(float), g["neg"].to_numpy(float)
        rows = {k: {"subset": label, "model": k, "n": int(pos.sum() + neg.sum()), "events": int(pos.sum()), "auc": auc(s, pos, neg)} for k, s in S.items()}
        bs = {k: np.array([]) for k in S}
        if boot:
            _, bs = boot_auc(S, pos, neg, B, seed=int(rng.integers(1 << 30)))
            for k in S:
                rows[k] |= {"lo": np.percentile(bs[k], 2.5), "hi": np.percentile(bs[k], 97.5)}
        return list(rows.values()), {k: np.array(v) for k, v in bs.items()}, S, g

    rows, bs, S, g = block(raw, "all confirmation seasons")
    pos, neg = g["pos"].to_numpy(float), g["neg"].to_numpy(float)
    con = []
    for a, b in (("integer score", "simple (age, sex, comorbidity count)"), ("boosting (same inputs)", "integer score"),
                 ("logistic (main effects)", "integer score")):
        dd = bs[a] - bs[b]
        con.append({"contrast": f"{a} minus {b}", "delta": auc(S[a], pos, neg) - auc(S[b], pos, neg), "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5)})
    for y, dy in raw.groupby("year"):
        rows += block(dy, f"season {y}")[0]
    rows += block(raw[raw["early"] == 1], "notified within 3 days of onset")[0]
    rows += block(raw[raw["early"] == 0], "notified later or date missing")[0]
    sens = raw.assign(neg_all=raw["n"] - raw[pc])
    gs = agg(sens, pc, "neg_all"); Ss = scores(M, gs)
    rows.append({"subset": "unknown outcomes counted as survivors", "model": "integer score", "n": int(gs["n"].sum()),
                 "events": int(gs["pos"].sum()), "auc": auc(Ss["integer score"], gs["pos"], gs["neg"])})
    A = pd.DataFrame(rows); A.to_csv(OUT / f"{name}_auc.csv", index=False)
    C = pd.DataFrame(con); C.to_csv(OUT / f"{name}_contrasts.csv", index=False)

    # calibration of the logistic model + risk by integer-score band
    lp = S["logistic (main effects)"]
    cal = sm.GLM(np.column_stack([pos, neg]), sm.add_constant(lp), family=sm.families.Binomial()).fit()
    expected = (1 / (1 + np.exp(-lp)) * (pos + neg)).sum()
    sc = S["integer score"]
    t = pd.DataFrame({"score": sc, "pos": pos, "neg": neg}).groupby("score", as_index=False).sum().sort_values("score", ascending=False)
    t["cum_patients"] = (t["pos"] + t["neg"]).cumsum() / (pos.sum() + neg.sum()); t["cum_events"] = t["pos"].cumsum() / pos.sum()
    t["risk_per_1000"] = 1000 * t["pos"] / (t["pos"] + t["neg"])
    t.to_csv(OUT / f"{name}_score_distribution.csv", index=False)
    cap = lambda q: float(np.interp(q, t["cum_patients"], t["cum_events"]))
    q = np.quantile(np.repeat(sc, (pos + neg).astype(int)), [0.5, 0.8, 0.95, 0.99])
    bands = pd.cut(sc, [-np.inf, *np.unique(q), np.inf])
    bt = pd.DataFrame({"band": bands, "pos": pos, "neg": neg}).groupby("band", observed=True).sum()
    bt["share_patients"] = (bt["pos"] + bt["neg"]) / (pos.sum() + neg.sum()); bt["share_events"] = bt["pos"] / pos.sum()
    bt["risk_per_1000"] = 1000 * bt["pos"] / (bt["pos"] + bt["neg"])
    bt.reset_index().astype({"band": str}).to_csv(OUT / f"{name}_score_bands.csv", index=False)

    a = A.set_index(["subset", "model"])
    main = a.loc[("all confirmation seasons", "integer score")]
    seas = A[A["subset"].str.startswith("season") & (A["model"] == "integer score")]
    early = a.loc[("notified within 3 days of onset", "integer score"), "auc"]
    c = C.set_index("contrast")
    res = {"disease": disease, "outcome": pc, "developed_on": source or disease, "n": int(main["n"]), "events": int(main["events"]),
           "auc_score": float(main["auc"]), "auc_lo": float(main["lo"]), "auc_hi": float(main["hi"]),
           "min_season_auc": float(seas["auc"].min()), "auc_early_notified": float(early),
           "gain_over_simple": float(c.iloc[0]["delta"]), "gain_lo": float(c.iloc[0]["lo"]),
           "boosting_minus_score": float(c.iloc[1]["delta"]), "boosting_minus_score_hi": float(c.iloc[1]["hi"]),
           "calibration_slope": float(cal.params[1]), "observed_over_expected": float(pos.sum() / expected),
           "events_in_top5pct": cap(0.05), "events_in_top1pct": cap(0.01), "events_in_top20pct": cap(0.20)}
    res["E1"] = res["auc_score"] >= 0.80 and res["auc_lo"] > 0.78 and res["min_season_auc"] >= 0.78
    res["E2_additive"] = res["boosting_minus_score"] <= 0.02
    res["E3"] = res["gain_over_simple"] >= 0.02 and res["gain_lo"] > 0
    res["E4"] = 0.8 <= res["calibration_slope"] <= 1.2
    res["E5"] = res["auc_early_notified"] >= 0.78
    res["positive"] = bool(res["E1"] and res["E3"] and res["E4"] and res["E5"])
    (OUT / f"{name}_result.json").write_text(json.dumps(res, indent=2, default=bool))
    pd.set_option("display.width", 220)
    print(json.dumps(res, indent=1, default=bool)); print(A.round(4).to_string(index=False)); print(C.round(4).to_string(index=False)); print(bt.round(4))


if __name__ == "__main__":
    cmd, disease = sys.argv[1], sys.argv[2]
    kw = dict(pc=sys.argv[3], nc=sys.argv[4]) if len(sys.argv) > 4 else {}
    develop(disease, **kw) if cmd == "dev" else validate(disease, **kw)
