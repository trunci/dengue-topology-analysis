"""Topology of the death-risk landscape across diseases (results/landscape/PROTOCOL.md)."""
from __future__ import annotations
import json, os, pickle, sys, tempfile
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from .panels import RAW, DER, ROOT
from .patients import ITEMS as ARBO, AGE_EDGES
from .stats import logit_fit, FastAUC, boot_auc

OUT = ROOT / "results" / "landscape"
NB, QS, Q0, MIN_MODE, MIN_ABS, B, NRES = 7, (0.02, 0.05, 0.10), 0.05, 0.05, 30, 300, 20
RESP = ["FEBRE", "TOSSE", "GARGANTA", "DISPNEIA", "DESC_RESP", "SATURACAO", "DIARREIA", "VOMITO", "CARDIOPATI", "HEMATOLOGI",
        "SIND_DOWN", "HEPATICA", "ASMA", "DIABETES", "NEUROLOGIC", "PNEUMOPATI", "IMUNODEPRE", "RENAL", "OBESIDADE"]
SPECS = {
    "dengue": dict(kind="arbo", items=ARBO, dev=(2015, 2021), conf=(2022, 2026)),
    "chikungunya": dict(kind="arbo", items=ARBO, dev=(2017, 2021), conf=(2022, 2026)),
    "leptospirosis": dict(kind="sinan", prefix="LEPT", death=2, dev=(2007, 2018), conf=(2019, 2026),
                          items=["CLI_FEBRE", "CLI_MIALGI", "CLI_CEFALE", "CLI_PROST", "CLI_CONGES", "CLI_PANTUR", "CLI_VOMITO", "CLI_DIARRE",
                                 "CLI_ICTERI", "CLI_RENAL", "CLI_RESPIR", "CLI_CARDIA", "CLI_HEMOPU", "CLI_HEMORR", "CLI_MENING"]),
    "leishmaniasis": dict(kind="sinan", prefix="LEIV", death=3, dev=(2007, 2018), conf=(2019, 2026),
                          items=["FEBRE", "FRAQUEZA", "EDEMA", "EMAGRA", "TOSSE", "PALIDEZ", "BACO", "INFECCIOSO", "FEN_HEMORR", "FIGADO", "ICTERICIA", "HIV"]),
    "meningitis": dict(kind="sinan", prefix="MENI", death=2, dev=(2007, 2018), conf=(2019, 2026),
                       items=["CLI_CEFALE", "CLI_FEBRE", "CLI_VOMITO", "CLI_CONVUL", "CLI_RIGIDE", "CLI_KERNIG", "CLI_ABAULA", "CLI_COMA", "CLI_PETEQU",
                              "ANT_AIDS", "ANT_IRA", "ANT_TUBE", "ANT_TRAUMA", "ANT_INF_HO"]),
    "spotted_fever": dict(kind="sinan", prefix="FMAC", death=2, dev=(2007, 2018), conf=(2019, 2026),
                          items=["FEBRE", "CEFALEIA", "ABDOMINAL", "MIALGIA", "NAUSEA", "EXANTEMA", "DIARREIA", "ICTERICIA", "HIPEREMIA", "HEPATOME", "PETEQUIAS",
                                 "HEMORRAG", "LINFADENO", "CONVULSAO", "NECROSE", "PROSTACAO", "CHOQUE", "COMA", "HEMORRAGI", "RESPIRATO", "OLIGURIA"]),
    "covid": dict(kind="srag", cls=5, items=RESP, dev=(2020, 2021), conf=(2022, 2026)),
    "influenza": dict(kind="srag", cls=1, items=RESP, dev=(2019, 2023), conf=(2024, 2026)),
    "other_resp_virus": dict(kind="srag", cls=2, items=RESP, dev=(2019, 2023), conf=(2024, 2026)),
}


# ------------------------------------------------------------------ data -----
def _band(age):
    return np.digitize(age, AGE_EDGES[1:-1]).astype(np.int8)


def _sinan_year(sp, y):
    f = RAW / "sinan_other" / f"{sp['prefix']}BR{str(y)[-2:]}.dbc"
    if not f.exists():
        return None
    import pyreaddbc, dbfread
    dbf = tempfile.mktemp(suffix=".dbf"); pyreaddbc.dbc2dbf(str(f), dbf)
    t = pd.DataFrame(iter(dbfread.DBF(dbf, encoding="latin-1"))); os.remove(dbf)
    t = t[t["CLASSI_FIN"].astype(str).str.strip() == "1"]
    I = t[sp["items"]].astype(str).apply(lambda s: s.str.strip())
    a = pd.to_numeric(t["NU_IDADE_N"], errors="coerce")
    age = np.where(a // 1000 == 4, a % 1000, np.where(a // 1000 < 4, 0, np.nan))
    ok = I.isin(["1", "2"]).any(axis=1) & pd.Series(age, index=t.index).between(0, 110) & t["CS_SEXO"].isin(["M", "F"])
    d = (I[ok] == "1").astype(np.int8)
    d["band"] = _band(age[ok.to_numpy()]); d["male"] = (t.loc[ok, "CS_SEXO"] == "M").astype(np.int8)
    ev = pd.to_numeric(t.loc[ok, "EVOLUCAO"], errors="coerce")
    d["y"] = np.where(ev == sp["death"], 1, np.where(ev == 1, 0, -1)).astype(np.int8)
    d.attrs["confirmed"] = len(t)
    return d


def _srag_year(y):
    p = DER / f"srag_{y}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    f = RAW / "srag" / f"INFLUD{y}.csv"
    need = RESP + ["CLASSI_FIN", "EVOLUCAO", "NU_IDADE_N", "TP_IDADE", "CS_SEXO", "FATOR_RISC"]
    out = []
    for ch in pd.read_csv(f, sep=";", usecols=lambda c: c in need, dtype=str, encoding="latin-1", chunksize=500_000, on_bad_lines="skip"):
        cls = pd.to_numeric(ch["CLASSI_FIN"], errors="coerce")
        ch = ch[cls.isin([1, 2, 5])]
        I = ch[RESP].apply(pd.to_numeric, errors="coerce")
        a = pd.to_numeric(ch["NU_IDADE_N"], errors="coerce"); tp = pd.to_numeric(ch["TP_IDADE"], errors="coerce")
        age = np.where(tp == 3, a, np.where(tp.isin([1, 2]), 0, np.nan))
        ok = I[RESP[:8]].isin([1, 2]).any(axis=1) & pd.Series(age, index=ch.index).between(0, 110) & ch["CS_SEXO"].isin(["M", "F"])
        d = (I[ok] == 1).astype(np.int8)
        d["band"] = _band(age[ok.to_numpy()]); d["male"] = (ch.loc[ok, "CS_SEXO"] == "M").astype(np.int8)
        ev = pd.to_numeric(ch.loc[ok, "EVOLUCAO"], errors="coerce")
        d["y"] = np.where(ev == 2, 1, np.where(ev == 1, 0, -1)).astype(np.int8)
        d["cls"] = pd.to_numeric(ch.loc[ok, "CLASSI_FIN"], errors="coerce").astype(np.int8)
        out.append(d)
    d = pd.concat(out, ignore_index=True); d.to_parquet(p, index=False)
    return d


def _year(name, y):
    sp = SPECS[name]
    if sp["kind"] == "arbo":
        p = DER / f"patients_{name}_{y}.parquet"
        if not p.exists():
            return None
        d = pd.read_parquet(p)
        d["band"] = d["age_band"]; d["y"] = np.where(d["evolucao"] == 2, 1, np.where(d["evolucao"] == 1, 0, -1))
        return d
    if sp["kind"] == "sinan":
        return _sinan_year(sp, y)
    d = _srag_year(y)
    return d[d["cls"] == sp["cls"]]


def cells(name, phase):
    p = DER / f"ls_cells_{name}_{phase}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    sp = SPECS[name]; out = []
    for y in range(sp[phase][0], sp[phase][1] + 1):
        d = _year(name, y)
        if d is None or len(d) == 0:
            continue
        bits = np.zeros(len(d), dtype=np.int64)
        for i, c in enumerate(sp["items"]):
            bits |= d[c].to_numpy(np.int64) << i
        d = pd.DataFrame({"key": bits * 8 + d["band"].to_numpy(np.int64), "male": d["male"].to_numpy(),
                          "pos": (d["y"].to_numpy() == 1).astype(int), "neg": (d["y"].to_numpy() == 0).astype(int), "n": 1})
        g = d.groupby(["key", "male"], as_index=False).sum(); g["year"] = y; out.append(g)
    out = pd.concat(out, ignore_index=True); out.to_parquet(p, index=False)
    return out


# ---------------------------------------------------------------- models -----
def unpack(keys, ni):
    bits, band = keys >> 3, keys & 7
    return np.column_stack([((bits[:, None] >> np.arange(ni)[None, :]) & 1).astype(float), band.astype(float)])


def X_add(keys, ni, male=None):
    V = unpack(keys, ni); A = np.eye(NB)[V[:, ni].astype(int)][:, [0, 1, 3, 4, 5, 6]]
    return np.column_stack([A, V[:, :ni]] + ([] if male is None else [np.asarray(male, float)]))


def X_simple(keys, ni, male):
    V = unpack(keys, ni)
    return np.column_stack([np.eye(NB)[V[:, ni].astype(int)][:, [0, 1, 3, 4, 5, 6]], np.asarray(male, float)])


def X_raw(keys, ni, male=None):
    V = unpack(keys, ni)
    return V if male is None else np.column_stack([V, np.asarray(male, float)])


def gb_fit(X, pos, neg, seed=0):
    Xa = np.vstack([X, X]); ya = np.r_[np.ones(len(X)), np.zeros(len(X))]; wa = np.r_[pos, neg].astype(float); k = wa > 0
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                       min_samples_leaf=50, random_state=seed)
    return m.fit(Xa[k], ya[k], sample_weight=wa[k])


# -------------------------------------------------------------- topology -----
def adjacency(keys, ni):
    n = len(keys); rows, cols = [], []
    band = keys & 7
    cand = [keys ^ (1 << (b + 3)) for b in range(ni)] + [np.where(band < NB - 1, keys + 1, -1), np.where(band > 0, keys - 1, -1)]
    for nk in cand:
        pos = np.searchsorted(keys, nk); pos[pos >= n] = n - 1
        hit = keys[pos] == nk
        rows.append(np.flatnonzero(hit)); cols.append(pos[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))


def modes(w, A, risk, q):
    o = np.argsort(-risk, kind="stable"); cw = np.cumsum(w[o]) / w.sum()
    thr = risk[o][min(np.searchsorted(cw, q), len(o) - 1)]
    hi = np.flatnonzero(risk >= thr); lab = np.full(len(w), -1)
    _, cl = connected_components(A[hi][:, hi], directed=False)
    size = pd.Series(w[hi]).groupby(cl).sum()
    keep = size[(size >= MIN_MODE * w[hi].sum()) & (size >= MIN_ABS)].sort_values(ascending=False).index
    remap = {c: i for i, c in enumerate(keep)}
    lab[hi] = [remap.get(c, -2) for c in cl]
    return lab, len(keep), float(thr)


def describe(g, lab, items):
    ni = len(items); V = unpack(g["key"].to_numpy(), ni); w = g["n"].to_numpy(float); rows = []
    for k in sorted(set(lab)):
        m = lab == k
        r = {"mode": int(k), "profiles": int(m.sum()), "patients": w[m].sum(), "share": w[m].sum() / w.sum(),
             "events": g["pos"][m].sum(), "known": g["pos"][m].sum() + g["neg"][m].sum(),
             "age60plus": np.average(V[m, ni] >= 5, weights=w[m]), "age_under15": np.average(V[m, ni] <= 1, weights=w[m]),
             "age_under5": np.average(V[m, ni] == 0, weights=w[m]), "n_items": np.average(V[m, :ni].sum(1), weights=w[m])}
        r |= {c: np.average(V[m, i], weights=w[m]) for i, c in enumerate(items)}
        rows.append(r)
    return pd.DataFrame(rows)


def dev(name):
    OUT.mkdir(parents=True, exist_ok=True)
    items = SPECS[name]["items"]; ni = len(items)
    c = cells(name, "dev")
    gk = c.groupby("key", as_index=False)[["pos", "neg", "n"]].sum().sort_values("key").reset_index(drop=True)
    gs = c.groupby(["key", "male"], as_index=False)[["pos", "neg", "n"]].sum()
    n, ev = int(gk["n"].sum()), int(gk["pos"].sum())
    min_n = 20 if n >= 1e6 else 10 if n >= 1e5 else 3
    flex = gb_fit(X_raw(gk["key"].to_numpy(), ni), gk["pos"], gk["neg"])
    add = logit_fit(X_add(gk["key"].to_numpy(), ni), gk["pos"], gk["neg"])
    g = gk[gk["n"] >= min_n].reset_index(drop=True); keys = g["key"].to_numpy(); w = g["n"].to_numpy(float)
    A = adjacency(keys, ni)
    rf = flex.predict_proba(X_raw(keys, ni))[:, 1]; ra = add.decision_function(X_add(keys, ni))
    kf, ka, lab0, thr0 = {}, {}, None, None
    for q in QS:
        lab, K, thr = modes(w, A, rf, q); kf[str(q)] = K
        ka[str(q)] = modes(w, A, ra, q)[1]
        if q == Q0:
            lab0, thr0 = lab, thr
    rng = np.random.default_rng(11); ks, kas = [], []
    for b in range(NRES):
        pb, nb = rng.poisson(gk["pos"]), rng.poisson(gk["neg"])
        mb = gb_fit(X_raw(gk["key"].to_numpy(), ni), pb, nb, seed=b)
        ks.append(modes(w, A, mb.predict_proba(X_raw(keys, ni))[:, 1], Q0)[1])
        ab = logit_fit(X_add(gk["key"].to_numpy(), ni), pb, nb)
        kas.append(modes(w, A, ab.decision_function(X_add(keys, ni)), Q0)[1])
    ks, kas = np.array(ks), np.array(kas)
    desc = describe(g, lab0, items); desc.to_csv(OUT / f"{name}_dev_modes.csv", index=False)
    K = gs["key"].to_numpy(); M = gs["male"].to_numpy()
    models = {"lr": logit_fit(X_add(K, ni, M), gs["pos"], gs["neg"]), "simple": logit_fit(X_simple(K, ni, M), gs["pos"], gs["neg"]),
              "gb": gb_fit(X_raw(K, ni, M), gs["pos"], gs["neg"])}
    fz = {"cohort": name, "dev_n": n, "dev_known": int(gk["pos"].sum() + gk["neg"].sum()), "dev_deaths": ev, "items": ni, "profiles": len(gk),
          "min_n": min_n, "lattice_profiles": len(keys), "lattice_patient_share": float(w.sum() / n),
          "K_flex": kf, "K_add": ka, "K_flex_resamples": ks.tolist(), "K_add_resamples": kas.tolist(),
          "share_resamples_excess": float((ks > kas).mean()), "flagged": bool(kf[str(Q0)] > ka[str(Q0)] and (ks > kas).mean() >= 0.6)}
    (OUT / f"{name}_dev.json").write_text(json.dumps(fz, indent=1))
    pickle.dump({"flex": flex, "keys": keys, "lab": lab0, "thr": thr0, **models}, open(OUT / f"{name}_frozen.pkl", "wb"))
    print(json.dumps(fz))
    print(desc[["mode", "profiles", "patients", "share", "events", "age60plus", "age_under15", "age_under5", "n_items"]].round(3).to_string(index=False), flush=True)


def assign(F, keys, ni):
    lab = pd.Series(F["lab"], index=F["keys"]).reindex(keys).to_numpy(dtype=float, copy=True)
    miss = np.isnan(lab)
    if miss.any():
        km = keys[miss]; risk = F["flex"].predict_proba(X_raw(km, ni))[:, 1]
        out = np.where(risk >= F["thr"], -2.0, -1.0)
        allk = np.concatenate([F["keys"], km]); o = np.argsort(allk); A = adjacency(allk[o], ni)
        inv = np.empty(len(allk), int); inv[o] = np.arange(len(allk))
        labs = np.concatenate([F["lab"], np.full(len(km), -9)])[o]
        for j in np.flatnonzero(out == -2.0):
            i = inv[len(F["keys"]) + j]
            nb = labs[A.indices[A.indptr[i]:A.indptr[i + 1]]]; nb = nb[nb >= 0]
            if len(nb):
                out[j] = np.bincount(nb.astype(int)).argmax()
        lab[miss] = out
    return lab.astype(int)


def conf(name):
    items = SPECS[name]["items"]; ni = len(items)
    F = pickle.load(open(OUT / f"{name}_frozen.pkl", "rb")); D = json.load(open(OUT / f"{name}_dev.json"))
    c = cells(name, "conf")
    gs = c.groupby(["key", "male"], as_index=False)[["pos", "neg", "n"]].sum(); gs = gs[(gs["pos"] + gs["neg"]) > 0]
    K, M = gs["key"].to_numpy(), gs["male"].to_numpy(); pos, neg = gs["pos"].to_numpy(float), gs["neg"].to_numpy(float)
    S = {"additive": F["lr"].decision_function(X_add(K, ni, M)), "simple": F["simple"].decision_function(X_simple(K, ni, M)),
         "boosting": F["gb"].predict_proba(X_raw(K, ni, M))[:, 1]}
    pt, bs = boot_auc(S, pos, neg, B, seed=3)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    gap = bs["boosting"] - bs["additive"]; gain = bs["additive"] - bs["simple"]
    cal = sm.GLM(np.column_stack([pos, neg]), sm.add_constant(S["additive"]), family=sm.families.Binomial()).fit()
    oe = pos.sum() / (1 / (1 + np.exp(-S["additive"])) * (pos + neg)).sum()
    seas = []
    for y, dy in c.groupby("year"):
        g = dy[(dy["pos"] + dy["neg"]) > 0]
        if g["pos"].sum() >= 20:
            s = F["lr"].decision_function(X_add(g["key"].to_numpy(), ni, g["male"].to_numpy()))
            seas.append(FastAUC(s)(g["pos"].to_numpy(float), g["neg"].to_numpy(float)))
    # modes
    gk = c.groupby("key", as_index=False)[["pos", "neg", "n"]].sum()
    lab = assign(F, gk["key"].to_numpy(), ni); desc = describe(gk, lab, items)
    P, N = gk["pos"].sum(), gk["neg"].sum()
    a, b = desc["events"], desc["known"] - desc["events"]
    desc["risk"] = a / desc["known"]; desc["or"] = (a / b.clip(lower=0.5)) / (P / N)
    se = np.sqrt(1 / a.clip(lower=0.5) + 1 / b.clip(lower=0.5) + 1 / P + 1 / N)
    desc["or_lo"], desc["or_hi"] = desc["or"] * np.exp(-1.96 * se), desc["or"] * np.exp(1.96 * se)
    desc["L1"] = (desc["or"] >= 3) & (desc["or_lo"] > 2); desc["share_of_deaths"] = a / P
    desc.to_csv(OUT / f"{name}_conf_modes.csv", index=False)
    m = desc[desc["mode"] >= 0]; cols = items + ["age60plus", "age_under15"]; pairs = []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            dif = (m.iloc[i][cols] - m.iloc[j][cols]).astype(float).abs()
            pairs.append({"a": int(m.iloc[i]["mode"]), "b": int(m.iloc[j]["mode"]), "max_diff": float(dif.max()), "item": dif.idxmax()})
    res = {"cohort": name, "conf_n": int(c["n"].sum()), "conf_known": int(pos.sum() + neg.sum()), "conf_deaths": int(pos.sum()),
           "lethality": float(pos.sum() / (pos.sum() + neg.sum())),
           "auc_additive": pt["additive"], "auc_additive_ci": ci(bs["additive"]), "auc_simple": pt["simple"], "auc_boosting": pt["boosting"],
           "gain_over_simple": pt["additive"] - pt["simple"], "gain_ci": ci(gain),
           "gap_boosting_minus_additive": pt["boosting"] - pt["additive"], "gap_ci": ci(gap),
           "min_season_auc": float(min(seas)) if seas else None, "calibration_slope": float(cal.params[1]), "observed_over_expected": float(oe),
           "K_flex": D["K_flex"][str(Q0)], "K_add": D["K_add"][str(Q0)], "flagged": D["flagged"],
           "modes": int(len(m)), "modes_L1": int(m["L1"].sum()), "L2_all_pairs_distinct": bool(all(p["max_diff"] >= 0.30 for p in pairs)) if pairs else None,
           "pairs": pairs, "mode_share_of_deaths": float(m["share_of_deaths"].sum()), "mode_share_of_patients": float(m["share"].sum())}
    res["L3_prediction_met"] = (res["gap_boosting_minus_additive"] > 0.01 and res["gap_ci"][0] > 0) if res["flagged"] else None
    (OUT / f"{name}_conf.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    print(desc[["mode", "patients", "share", "events", "risk", "or", "or_lo", "or_hi", "L1", "share_of_deaths", "age60plus", "age_under15", "age_under5", "n_items"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    names = sys.argv[2:] or list(SPECS)
    for nm in names:
        {"dev": dev, "conf": conf, "cells": lambda x: [cells(x, "dev"), cells(x, "conf")]}[sys.argv[1]](nm)
