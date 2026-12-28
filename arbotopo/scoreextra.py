"""Exploratory analyses of the frozen risk score (labelled exploratory in the protocol)."""
from __future__ import annotations
import json, pickle
import numpy as np
import pandas as pd
from . import phenotypes as P, riskscore as R
from .patients import ITEMS
from .panels import DER
from .stats import FastAUC, logit_fit

OUT = R.OUT
REGION = {1: "North", 2: "Northeast", 3: "Southeast", 4: "South", 5: "Centre-West"}


def patient_scores(disease, years, M):
    rows = []
    for y in years:
        d = pd.read_parquet(DER / f"patients_{disease}_{y}.parquet")
        X = np.column_stack([np.eye(P.NB)[d["age_band"]][:, [0, 1, 3, 4, 5, 6]], d["male"].to_numpy(float), d[ITEMS].to_numpy(float)])
        d["score"] = X @ M["pts"]; d["lp"] = M["lr"].decision_function(X)
        d["n_com"] = d[ITEMS[14:]].sum(1)
        rows.append(d[["year", "score", "lp", "age_band", "male", "uf", "criterio", "evolucao", "hosp", "classi", "n_com", "delay"]])
    return pd.concat(rows, ignore_index=True)


def auc_of(d, col="score"):
    d = d[d["evolucao"].isin([1, 2])]
    g = d.assign(pos=(d["evolucao"] == 2).astype(float), neg=(d["evolucao"] == 1).astype(float)).groupby(col)[["pos", "neg"]].sum()
    if g["pos"].sum() < 20:
        return np.nan, int(g["pos"].sum()), int(g.sum().sum())
    return FastAUC(g.index.to_numpy())(g["pos"].to_numpy(), g["neg"].to_numpy()), int(g["pos"].sum()), int(g.sum().sum())


def main():
    M = pickle.load(open(OUT / "dengue_death_models.pkl", "rb"))
    d = patient_scores("dengue", range(2022, 2027), M)
    rows = []
    def add(label, sub):
        a, e, n = auc_of(sub); rows.append({"subgroup": label, "n": n, "deaths": e, "auc": a})
    add("all", d)
    for r, name in REGION.items():
        add(f"region: {name}", d[d["uf"] // 10 == r])
    for b, name in enumerate(R.BANDS):
        add(f"age {name}", d[d["age_band"] == b])
    add("sex: female", d[d["male"] == 0]); add("sex: male", d[d["male"] == 1])
    add("laboratory-confirmed", d[d["criterio"] == 1]); add("clinical-epidemiological", d[d["criterio"] == 2])
    add("no comorbidity recorded", d[d["n_com"] == 0]); add("any comorbidity", d[d["n_com"] > 0])
    add("excluding ≥5 comorbidities ticked", d[d["n_com"] < 5])
    add("hospitalised", d[d["hosp"] == 1]); add("not hospitalised", d[d["hosp"] == 2])
    sub = pd.DataFrame(rows); sub.to_csv(OUT / "dengue_death_subgroups.csv", index=False)
    art = {"share_ge5_comorbid": float((d["n_com"] >= 5).mean()), "share_all7": float((d["n_com"] == 7).mean())}

    # calibration by decile of predicted risk (logistic model, no recalibration)
    k = d[d["evolucao"].isin([1, 2])].copy(); k["p"] = 1 / (1 + np.exp(-k["lp"])); k["death"] = (k["evolucao"] == 2).astype(int)
    k["decile"] = pd.qcut(k["p"].rank(method="first"), 10, labels=False)
    cal = k.groupby("decile").agg(n=("p", "size"), predicted_per_1000=("p", lambda s: 1000 * s.mean()), observed_per_1000=("death", lambda s: 1000 * s.mean()), deaths=("death", "sum")).reset_index()
    cal.to_csv(OUT / "dengue_death_calibration_deciles.csv", index=False)
    top = k[k["p"] >= k["p"].quantile(0.99)]
    vt = k.assign(v=pd.qcut(k["p"].rank(method="first"), 100, labels=False)).groupby("v").agg(pred=("p", "mean"), obs=("death", "mean"), n=("p", "size")).reset_index()
    vt.to_csv(OUT / "dengue_death_calibration_percentiles.csv", index=False)

    # score vs later clinical course (not a predictor comparison — shows what the score tracks)
    k["band"] = pd.cut(k["score"], [-np.inf, 1, 5, 9, 14, np.inf], labels=["≤1", "2–5", "6–9", "10–14", "≥15"])
    course = k.groupby("band", observed=True).agg(n=("p", "size"), deaths=("death", "sum"),
        death_per_1000=("death", lambda s: 1000 * s.mean()),
        hospitalised_pct=("hosp", lambda s: 100 * (s == 1).sum() / max(s.isin([1, 2]).sum(), 1)),
        severe_pct=("classi", lambda s: 100 * (s == 12).mean()), warning_signs_pct=("classi", lambda s: 100 * (s == 11).mean())).reset_index()
    course.to_csv(OUT / "dengue_death_score_bands_course.csv", index=False)

    # sensitivity: redevelop without the suspected data-entry artefact
    tr = R.cells("dengue", "dev"); V = P.unpack(tr["key"].to_numpy()); tr = tr[V[:, 14:21].sum(1) < 5]
    g = R.agg(tr, "death", "cure"); lr = logit_fit(R.X_main(g), g["pos"], g["neg"], C=1e6)
    coef = lr.coef_[0]; unit = np.abs(coef)[np.abs(coef) >= 0.2].min(); pts2 = np.round(coef / unit).astype(int)
    te = R.cells("dengue", "conf"); gt = R.agg(te, "death", "cure"); gt = gt[(gt.pos + gt.neg) > 0]
    a2 = FastAUC(R.X_main(gt) @ pts2)(gt["pos"].to_numpy(float), gt["neg"].to_numpy(float))
    pd.DataFrame({"term": R.NAMES, "points_main": M["pts"], "points_without_artefact": pts2, "coef_without_artefact": coef}).to_csv(OUT / "dengue_death_score_sensitivity.csv", index=False)
    art |= {"auc_conf_score_redeveloped_without_artefact": a2}
    (OUT / "dengue_death_extra.json").write_text(json.dumps(art, indent=2))
    pd.set_option("display.width", 220)
    print(sub.round(4).to_string(index=False)); print(art); print(cal.round(3).to_string(index=False)); print(course.round(3).to_string(index=False))
    print(pd.read_csv(OUT / "dengue_death_score_sensitivity.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
