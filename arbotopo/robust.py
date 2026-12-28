"""Post hoc robustness analyses of the frozen dengue death score (PROTOCOL.md, R1–R4)."""
from __future__ import annotations
import pickle, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from .panels import RAW, DER, ROOT
from .patients import ITEMS, OTHER
from .stats import logit_fit, boot_auc, FastAUC
from . import riskscore as R

OUT = ROOT / "results" / "robust"
CONF, DEV = range(2022, 2027), range(2015, 2022)
ALRM = ["ALRM_HIPOT", "ALRM_PLAQ", "ALRM_VOM", "ALRM_SANG", "ALRM_HEMAT", "ALRM_ABDOM", "ALRM_LETAR", "ALRM_HEPAT", "ALRM_LIQ"]
DATES = ["DT_NOTIFIC", "DT_OBITO", "DT_INTERNA", "DT_DIGITA"]
REG = {1: "North", 2: "Northeast", 3: "Southeast", 4: "South", 5: "Centre-West"}


def extra(year):
    """Dates and warning signs for exactly the rows of patients_dengue_<year>.parquet."""
    p = DER / f"robust_dengue_{year}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    out = []
    for ch in pd.read_csv(RAW / f"DENGBR{str(year)[-2:]}.csv", usecols=lambda c: c in ITEMS + OTHER + ALRM + DATES, low_memory=False, chunksize=1_000_000):
        ch = ch[pd.to_numeric(ch["CLASSI_FIN"], errors="coerce") != 5]
        I = ch[ITEMS].apply(pd.to_numeric, errors="coerce"); ok = I.isin([1, 2]).all(axis=1)
        a = pd.to_numeric(ch["NU_IDADE_N"], errors="coerce")
        age = np.where(a // 1000 == 4, a % 1000, np.where(a // 1000 < 4, 0, np.nan))
        ok &= pd.Series(age, index=ch.index).between(0, 110) & ch["CS_SEXO"].isin(["M", "F"])
        ch = ch[ok]
        D = {c: pd.to_datetime(ch[c], errors="coerce") for c in DATES}
        for c in DATES:
            D[c] = D[c].where(D[c].dt.year.between(2000, 2027))
        dd = lambda a, b: (D[a] - D[b]).dt.days.clip(-999, 999).fillna(-9999).astype(np.int16)
        e = pd.DataFrame({"obito_minus_notif": dd("DT_OBITO", "DT_NOTIFIC"), "digita_minus_obito": dd("DT_DIGITA", "DT_OBITO"),
                          "digita_minus_notif": dd("DT_DIGITA", "DT_NOTIFIC"), "interna_minus_notif": dd("DT_INTERNA", "DT_NOTIFIC"),
                          "any_alarm": (ch[ALRM].apply(pd.to_numeric, errors="coerce") == 1).any(axis=1).astype(np.int8),
                          "age_lt2": (((a[ok] // 1000 < 4)) | ((a[ok] // 1000 == 4) & (a[ok] % 1000 < 2))).astype(np.int8)})
        out.append(e)
    e = pd.concat(out, ignore_index=True); e.to_parquet(p, index=False)
    return e


def frame(years, with_extra):
    M = pickle.load(open(R.OUT / "dengue_death_models.pkl", "rb")); out = []
    for y in years:
        d = pd.read_parquet(DER / f"patients_dengue_{y}.parquet")
        if with_extra:
            e = extra(y); assert len(e) == len(d), (y, len(e), len(d))
            d = pd.concat([d, e], axis=1)
        bits = np.zeros(len(d), dtype=np.int64)
        for i, c in enumerate(ITEMS):
            bits |= d[c].to_numpy(np.int64) << i
        d["key"] = bits * 8 + d["age_band"].to_numpy(np.int64)
        k = d[["key", "male"]].drop_duplicates()
        k["score"] = R.X_main(k) @ M["pts"]; k["lp"] = M["lr"].decision_function(R.X_main(k))
        d = d.merge(k, on=["key", "male"], how="left")
        d["groupB"] = ((d["age"] >= 65) | (d.get("age_lt2", 0) == 1) | d["pregnant"].between(1, 4) | (d[ITEMS[14:]].sum(axis=1) > 0)
                       | (d["PETEQUIA_N"] == 1) | (d["LACO"] == 1)).astype(np.int8)
        keep = ["key", "male", "score", "lp", "evolucao", "classi", "hosp", "uf", "year", "groupB"] + (list(e.columns) if with_extra else [])
        out.append(d[keep])
    d = pd.concat(out, ignore_index=True)
    return d[d["evolucao"].isin([1, 2])].assign(dead=lambda x: (x["evolucao"] == 2).astype(int)).reset_index(drop=True)


def auc_ci(d, label, seed=1):
    t = d.groupby("score")["dead"].agg(["sum", "count"]); pos = t["sum"].to_numpy(float); neg = (t["count"] - t["sum"]).to_numpy(float)
    pt, bs = boot_auc({"s": t.index.to_numpy(float)}, pos, neg, 500, seed)
    return {"analysis": label, "n": int(len(d)), "deaths": int(pos.sum()), "auc": pt["s"], "lo": np.percentile(bs["s"], 2.5), "hi": np.percentile(bs["s"], 97.5)}


def run():
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 220)
    d = frame(CONF, True); dead = d["dead"] == 1
    # ---- R1
    has_ob = d["obito_minus_notif"] > -9999; typed = d["digita_minus_notif"].between(0, 7)
    pre_typed = (d["digita_minus_obito"] < 0) & (d["digita_minus_obito"] > -9999)
    first = ~((d["hosp"] == 1) & (d["interna_minus_notif"] <= 0) & (d["interna_minus_notif"] > -9999))
    rows = [auc_ci(d, "all (reference)"),
            auc_ci(d[~dead | has_ob], "deaths with a recorded date of death"),
            auc_ci(d[~dead | (d["obito_minus_notif"] >= 1)], "R1a deaths notified ≥1 day before death"),
            auc_ci(d[~dead | (d["obito_minus_notif"] >= 3)], "R1a deaths notified ≥3 days before death"),
            auc_ci(d[typed & (~dead | pre_typed)], "R1b typed ≤7 days; deaths typed before death"),
            auc_ci(d[first], "R1c not yet admitted at notification"),
            auc_ci(d[first & typed & (~dead | pre_typed)], "R1d b and c together")]
    r1 = pd.DataFrame(rows); r1.to_csv(OUT / "R1_information_bias.csv", index=False); print(r1.round(4).to_string(index=False))
    tim = pd.DataFrame({"deaths": [int(dead.sum())], "with_death_date": [int((dead & has_ob).sum())],
                        "notified_on_or_after_death": [int((dead & has_ob & (d["obito_minus_notif"] <= 0)).sum())],
                        "notified_1_2_days_before": [int((dead & d["obito_minus_notif"].between(1, 2)).sum())],
                        "notified_3plus_days_before": [int((dead & (d["obito_minus_notif"] >= 3)).sum())],
                        "typed_before_death": [int((dead & pre_typed).sum())], "admitted_at_notification": [int((dead & ~first).sum())],
                        "survivors_admitted_at_notification": [int((~dead & ~first).sum())]})
    tim.to_csv(OUT / "R1_timing_of_deaths.csv", index=False); print(tim.T.to_string())
    # ---- R2
    n, D = len(d), dead.sum()
    def rule(flag, name):
        f = flag.to_numpy(bool); tp = (f & dead).sum()
        return {"rule": name, "share_flagged": f.mean(), "sensitivity": tp / D, "specificity": 1 - (f & ~dead).sum() / (n - D),
                "deaths_per_1000_flagged": 1000 * tp / f.sum(), "flagged_per_death": f.sum() / tp}
    def score_at(share):
        o = d["score"].to_numpy(); cut = np.quantile(o, 1 - share); f = o > cut
        rest = share * n - f.sum(); tie = o == cut                       # split ties to hit the share exactly
        tp = (f & dead).sum() + rest * (tie & dead).sum() / max(tie.sum(), 1)
        return {"rule": f"score, same share flagged ({share:.1%})", "share_flagged": share, "sensitivity": tp / D,
                "specificity": 1 - (share * n - tp) / (n - D), "deaths_per_1000_flagged": 1000 * tp / (share * n), "flagged_per_death": share * n / tp}
    gB = rule(d["groupB"] == 1, "group-B rule (available at notification)")
    cl = rule(d["classi"].isin([11, 12]), "final class: warning signs or severe (not available at notification)")
    r2 = pd.DataFrame([gB, score_at(gB["share_flagged"]), cl, score_at(cl["share_flagged"])])
    r2.to_csv(OUT / "R2_current_practice.csv", index=False); print(r2.round(4).to_string(index=False))
    r2b = pd.DataFrame([auc_ci(d[d["classi"] == c], f"within final class {c}") for c in (10, 11, 12)] +
                       [auc_ci(d[d["groupB"] == g], f"within group-B = {g}") for g in (0, 1)])
    r2b.to_csv(OUT / "R2_auc_within_class.csv", index=False); print(r2b.round(4).to_string(index=False))
    # ---- R3
    r3 = pd.DataFrame([rule(d["score"] >= c, f"score ≥ {c}") for c in (2, 4, 6, 8, 10, 12, 15, 18)])
    r3.to_csv(OUT / "R3_cutoffs.csv", index=False); print(r3.round(4).to_string(index=False))
    p = 1 / (1 + np.exp(-d["lp"].to_numpy())); y = dead.to_numpy(); prev = y.mean(); nb = []
    for t in (0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01):
        w = t / (1 - t); f = p >= t; g = d["groupB"].to_numpy(bool)
        nb.append({"threshold_per_1000": 1000 * t, "model": ((f & y).sum() - w * (f & ~y).sum()) / n, "group_B_rule": ((g & y).sum() - w * (g & ~y).sum()) / n,
                   "flag_all": prev - w * (1 - prev), "flag_none": 0.0, "model_share_flagged": f.mean()})
    r3b = pd.DataFrame(nb); r3b[["model", "group_B_rule", "flag_all"]] *= 1000
    r3b.to_csv(OUT / "R3_net_benefit_per_1000.csv", index=False); print(r3b.round(4).to_string(index=False))
    # ---- R4
    dv = frame(DEV, False); dv["region"] = dv["uf"] // 10; d["region"] = d["uf"] // 10; rows = []
    for r, name in REG.items():
        tr = dv[dv["region"] != r].groupby(["key", "male"], as_index=False).agg(pos=("dead", "sum"), n=("dead", "size"))
        m = logit_fit(R.X_main(tr), tr["pos"], tr["n"] - tr["pos"], C=1e6)
        te = d[d["region"] == r].groupby(["key", "male"], as_index=False).agg(pos=("dead", "sum"), n=("dead", "size"))
        lp = m.decision_function(R.X_main(te)); pos = te["pos"].to_numpy(float); neg = (te["n"] - te["pos"]).to_numpy(float)
        pt, bs = boot_auc({"s": np.round(lp, 3)}, pos, neg, 300, seed=r)
        cal = sm.GLM(np.column_stack([pos, neg]), sm.add_constant(lp), family=sm.families.Binomial()).fit()
        rows.append({"left_out_region": name, "dev_deaths_other_regions": int(tr["pos"].sum()), "n": int(te["n"].sum()), "deaths": int(pos.sum()),
                     "auc": pt["s"], "lo": np.percentile(bs["s"], 2.5), "hi": np.percentile(bs["s"], 97.5), "slope": cal.params[1],
                     "obs_over_exp": pos.sum() / (1 / (1 + np.exp(-lp)) * (pos + neg)).sum()})
    r4 = pd.DataFrame(rows); r4.to_csv(OUT / "R4_leave_one_region_out.csv", index=False); print(r4.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
