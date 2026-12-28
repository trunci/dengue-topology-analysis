"""External validation of a reduced dengue death model in Mexico (results/mexico/PROTOCOL.md)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from . import phenotypes as P, riskscore as R
from .patients import ITEMS
from .panels import RAW, ROOT
from .stats import logit_fit, boot_auc

OUT = ROOT / "results" / "mexico"
FILES = {2020: "mx_070121", 2021: "mx_060122", 2022: "mx_050123", 2023: "mx_030124", 2024: "mx_191224", 2025: "mx_060126"}
COM = {"DIABETES": "DIABETES", "HIPERTENSA": "HIPERTENSION", "RENAL": "ENFERMEDAD_RENAL", "HEPATOPAT": "CIRROSIS_HEPATICA", "ACIDO_PEPT": "ENFERMEDAD_ULC_PEPTICA"}
NAMES = [f"age {b}" for b in R.BANDS[:2] + R.BANDS[3:]] + ["male"] + list(COM)


def X(band, male, com, full=True):
    A = np.eye(7)[np.asarray(band, int)][:, [0, 1, 3, 4, 5, 6]]
    return np.column_stack([A, np.asarray(male, float)] + ([np.asarray(com, float)] if full else []))


def brazil(phase):
    c = R.cells("dengue", phase); V = P.unpack(c["key"].to_numpy())
    if phase == "dev":
        k = V[:, 14:21].sum(1) < 5; c, V = c[k], V[k]
    d = pd.DataFrame(V[:, [ITEMS.index(i) for i in COM]], columns=list(COM)); d["band"] = V[:, P.NI]; d["male"] = c["male"].to_numpy()
    d["pos"] = c["death"].to_numpy(); d["neg"] = c["cure"].to_numpy()
    return d.groupby(list(COM) + ["band", "male"], as_index=False)[["pos", "neg"]].sum()


def mexico():
    out = []
    for y, folder in list(FILES.items()) + [(2026, None)]:
        f = RAW / "mexico" / "mx2026_current.csv" if folder is None else sorted((RAW / "mexico" / folder).glob("*.csv"))[0]
        d = pd.read_csv(f, encoding="latin-1", low_memory=False); d["year"] = y; out.append(d)
    return pd.concat(out, ignore_index=True)


def evaluate(S, pos, neg, label, seed=1):
    pt, bs = boot_auc(S, pos, neg, 500, seed); r = {"set": label, "n": int(pos.sum() + neg.sum()), "deaths": int(pos.sum())}
    for k in S:
        r |= {f"auc_{k}": pt[k], f"{k}_lo": float(np.percentile(bs[k], 2.5)), f"{k}_hi": float(np.percentile(bs[k], 97.5))}
    if "reduced" in S and "age_sex" in S:
        dd = bs["reduced"] - bs["age_sex"]; r |= {"gain": pt["reduced"] - pt["age_sex"], "gain_lo": float(np.percentile(dd, 2.5)), "gain_hi": float(np.percentile(dd, 97.5))}
    lp = S["reduced"]; cal = sm.GLM(np.column_stack([pos, neg]), sm.add_constant(lp), family=sm.families.Binomial()).fit()
    r |= {"slope": float(cal.params[1]), "obs_over_exp": float(pos.sum() / (1 / (1 + np.exp(-lp)) * (pos + neg)).sum())}
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250)
    tr = brazil("dev"); cm = list(COM)
    m = logit_fit(X(tr["band"], tr["male"], tr[cm]), tr["pos"], tr["neg"], C=1e6); m0 = logit_fit(X(tr["band"], tr["male"], None, False), tr["pos"], tr["neg"], C=1e6)
    coef = m.coef_[0]; unit = np.abs(coef)[np.abs(coef) >= 0.2].min(); pts = np.round(coef / unit).astype(int)
    pd.DataFrame({"term": NAMES, "coef": coef, "odds_ratio": np.exp(coef), "points": pts}).to_csv(OUT / "reduced_model.csv", index=False)
    print(pd.DataFrame({"term": NAMES, "or": np.exp(coef).round(2), "points": pts}).to_string(index=False), "intercept", m.intercept_)
    def scores(band, male, com):
        return {"reduced": m.decision_function(X(band, male, com)), "age_sex": m0.decision_function(X(band, male, None, False)), "points": X(band, male, com) @ pts}
    rows = []
    te = brazil("conf"); te = te[(te["pos"] + te["neg"]) > 0]
    rows.append(evaluate(scores(te["band"], te["male"], te[cm]), te["pos"].to_numpy(float), te["neg"].to_numpy(float), "Brazil 2022–2026 (temporal)"))
    d = mexico(); n0 = len(d)
    print("sex x pregnancy:", pd.crosstab(d["SEXO"], d["EMBARAZO"]).to_dict()); print("status:", d["ESTATUS_CASO"].value_counts().to_dict(), "death:", d["DEFUNCION"].value_counts().to_dict())
    male_code = d.groupby("SEXO")["EMBARAZO"].apply(lambda s: (s == 1).mean()).idxmin()
    d = d[d["EDAD_ANOS"].between(0, 110) & d["SEXO"].isin([1, 2]) & d["DEFUNCION"].isin([1, 2])].copy()
    d["band"] = np.digitize(d["EDAD_ANOS"], [5, 15, 30, 45, 60, 75]); d["male"] = (d["SEXO"] == male_code).astype(int); d["dead"] = (d["DEFUNCION"] == 1).astype(int)
    for b, mx in COM.items():
        d[b] = (d[mx] == 1).astype(int)
    flow = {"records": n0, "valid_age_sex_outcome": len(d), "not_discarded": int((d["ESTATUS_CASO"] != 3).sum()), "male_code": int(male_code),
            "deaths_all": int(d["dead"].sum()), "deaths_not_discarded": int(d.loc[d["ESTATUS_CASO"] != 3, "dead"].sum())}
    def ev(sub, label, seed):
        g = sub.groupby(cm + ["band", "male"], as_index=False).agg(pos=("dead", "sum"), n=("dead", "size"))
        if g["pos"].sum() < 30:
            return
        rows.append(evaluate(scores(g["band"], g["male"], g[cm]), g["pos"].to_numpy(float), (g["n"] - g["pos"]).to_numpy(float), label, seed))
    main_ = d[d["ESTATUS_CASO"] != 3]
    ev(main_, "Mexico 2020–2026, probable + confirmed (primary)", 2)
    ev(d[d["ESTATUS_CASO"] == 2], "Mexico, confirmed only", 3); ev(d, "Mexico, all records incl. discarded", 4)
    ev(main_[main_["TIPO_PACIENTE"] == 1], "Mexico, ambulatory", 5); ev(main_[main_["TIPO_PACIENTE"] == 2], "Mexico, hospitalised", 6)
    for y, dy in main_.groupby("year"):
        ev(dy, f"Mexico {y}", 10 + y)
    t = pd.DataFrame(rows); t.to_csv(OUT / "validation.csv", index=False)
    p = t.iloc[1]; res = flow | {"M1": bool(p["auc_reduced"] >= 0.75 and p["reduced_lo"] > 0.72), "M2": bool(0.7 <= p["slope"] <= 1.3), "M3": bool(p["gain"] > 0 and p["gain_lo"] > 0)}
    prev = main_[cm].mean().round(4).to_dict(); res["mexico_comorbidity_prevalence"] = prev; res["mexico_lethality_pct"] = float(100 * main_["dead"].mean())
    (OUT / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
    print(t[["set", "n", "deaths", "auc_reduced", "reduced_lo", "reduced_hi", "auc_age_sex", "auc_points", "gain", "gain_lo", "slope", "obs_over_exp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
