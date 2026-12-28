"""A1 — topography of the death-risk landscape over clinical profiles (see PROTOCOL.md)."""
from __future__ import annotations
import json, pickle, sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from . import phenotypes as P, topology as T
from .patients import ITEMS
from .panels import DER, ROOT

OUT = ROOT / "results" / "riskmodes"
MIN_N, MULT, MIN_SHARE = 20, 5.0, 0.0005
OUTC = {"death": ("death", "cure"), "hosp": ("hosp", "nohosp")}


def adjacency(keys):
    """Sparse adjacency of the profile lattice (keys must be sorted)."""
    n = len(keys); rows, cols = [], []
    cand = [keys ^ (1 << (b + 3)) for b in range(P.NI)]
    band = keys & 7
    cand += [np.where(band < P.NB - 1, keys + 1, -1), np.where(band > 0, keys - 1, -1)]
    for nk in cand:
        pos = np.searchsorted(keys, nk); pos[pos >= n] = n - 1
        hit = keys[pos] == nk
        rows.append(np.flatnonzero(hit)); cols.append(pos[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))


def by_key(d, outcome):
    pc, nc = OUTC[outcome]
    g = d.groupby("key", as_index=False)[["n", pc, nc]].sum().sort_values("key").reset_index(drop=True)
    return g.rename(columns={pc: "pos", nc: "neg"})


def fit_risk(g):
    X = P.unpack(g["key"].to_numpy())
    Xa = np.vstack([X, X]); ya = np.r_[np.ones(len(X)), np.zeros(len(X))]; wa = np.r_[g["pos"], g["neg"]].astype(float)
    k = wa > 0
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                       min_samples_leaf=50, random_state=0)
    return m.fit(Xa[k], ya[k], sample_weight=wa[k])


def modes_at(g, A, risk, p0, mult, min_pat):
    hi = np.flatnonzero(risk >= mult * p0)
    lab = np.full(len(g), -1)
    if len(hi) == 0:
        return lab, 0
    _, cl = connected_components(A[hi][:, hi], directed=False)
    size = pd.Series(g["n"].to_numpy()[hi]).groupby(cl).sum()
    keep = size[size >= min_pat].sort_values(ascending=False).index
    remap = {c: i for i, c in enumerate(keep)}
    lab[hi] = [remap.get(c, -2) for c in cl]          # -2 = scattered high-risk, -1 = not high-risk
    return lab, len(keep)


def describe(g, lab, V=None):
    V = P.unpack(g["key"].to_numpy()) if V is None else V
    w = g["n"].to_numpy(float); rows = []
    for k in sorted(set(lab)):
        m = lab == k
        r = {"mode": int(k), "profiles": int(m.sum()), "patients": w[m].sum(), "share": w[m].sum() / w.sum(),
             "events": g["pos"][m].sum(), "risk_per_1000": 1000 * g["pos"][m].sum() / max(g["pos"][m].sum() + g["neg"][m].sum(), 1),
             "age60plus": np.average(V[m, P.NI] >= 5, weights=w[m]), "age_under15": np.average(V[m, P.NI] <= 1, weights=w[m]),
             "n_symptoms": np.average(V[m, :14].sum(1), weights=w[m]), "n_comorbid": np.average(V[m, 14:21].sum(1), weights=w[m])}
        r |= {c: np.average(V[m, i], weights=w[m]) for i, c in enumerate(ITEMS)}
        rows.append(r)
    return pd.DataFrame(rows)


def dev(disease, outcome="death"):
    OUT.mkdir(parents=True, exist_ok=True)
    g_all = by_key(pd.read_parquet(DER / f"cells_{disease}_dev.parquet"), outcome)
    model = fit_risk(g_all)
    p0 = g_all["pos"].sum() / (g_all["pos"].sum() + g_all["neg"].sum())
    g = g_all[g_all["n"] >= MIN_N].reset_index(drop=True)
    keys = g["key"].to_numpy(); A = adjacency(keys)
    risk = model.predict_proba(P.unpack(keys))[:, 1]
    min_pat = MIN_SHARE * g_all["n"].sum()
    lab, K = modes_at(g, A, risk, p0, MULT, min_pat)
    counts = {str(m): modes_at(g, A, risk, p0, m, min_pat)[1] for m in (3.0, 5.0, 10.0)}
    # persistence of risk peaks (log-odds), on the same lattice
    f = np.log(risk / (1 - risk))
    nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(len(keys))]
    mt = T.merge_tree(f, nbrs)
    peaks = np.flatnonzero(np.nan_to_num(mt.pers, nan=-1) >= np.log(2))
    pk = pd.DataFrame({"key": keys[peaks], "risk_ratio": risk[peaks] / p0, "persistence_log_odds": np.minimum(mt.pers[peaks], 99),
                       "patients": g["n"].to_numpy()[peaks], "mode": lab[peaks]})
    pk = pk[pk["risk_ratio"] >= MULT].sort_values("risk_ratio", ascending=False)
    pk.to_csv(OUT / f"{disease}_{outcome}_peaks.csv", index=False)
    # k-means on the same high-risk patients, same K
    hi = lab != -1; ari = np.nan
    if K >= 2:
        V = P.unpack(keys[hi]); w = g["n"].to_numpy(float)[hi]
        km = KMeans(K, n_init=10, random_state=0).fit(V, sample_weight=w)
        ari = P.weighted_ari(lab[hi], km.labels_, w)
    desc = describe(g, lab); desc.to_csv(OUT / f"{disease}_{outcome}_dev_modes.csv", index=False)
    frozen = {"disease": disease, "outcome": outcome, "p0_dev": float(p0), "modes": int(K), "modes_by_multiplier": counts,
              "lattice_profiles": len(keys), "lattice_patient_share": float(g["n"].sum() / g_all["n"].sum()),
              "high_risk_patient_share": float(g["n"][lab != -1].sum() / g_all["n"].sum()),
              "persistent_peaks_in_high_region": int(len(pk)), "ari_modes_vs_kmeans": float(ari)}
    (OUT / f"{disease}_{outcome}_frozen.json").write_text(json.dumps(frozen, indent=2))
    pickle.dump({"model": model, "keys": keys, "lab": lab, "p0": p0}, open(OUT / f"{disease}_{outcome}_frozen.pkl", "wb"))
    print(json.dumps(frozen, indent=1))
    cols = ["mode", "profiles", "patients", "share", "events", "risk_per_1000", "age60plus", "age_under15", "n_symptoms", "n_comorbid"]
    pd.set_option("display.width", 250); print(desc[cols].round(3).to_string(index=False))
    return frozen


def assign(F, keys):
    """Mode for arbitrary profiles, by the frozen rule."""
    s = pd.Series(F["lab"], index=F["keys"])
    lab = s.reindex(keys).to_numpy(dtype=float, copy=True)
    miss = np.isnan(lab)
    if miss.any():
        km = keys[miss]; risk = F["model"].predict_proba(P.unpack(km))[:, 1]
        out = np.where(risk >= MULT * F["p0"], -2.0, -1.0)
        allk = np.concatenate([F["keys"], km]); o = np.argsort(allk); A = adjacency(allk[o])
        inv = np.empty(len(allk), int); inv[o] = np.arange(len(allk))
        labs = np.concatenate([F["lab"], np.full(len(km), -9)])[o]
        for j in np.flatnonzero(out == -2.0):
            i = inv[len(F["keys"]) + j]
            nb = labs[A.indices[A.indptr[i]:A.indptr[i + 1]]]
            nb = nb[nb >= 0]
            if len(nb):
                out[j] = np.bincount(nb.astype(int)).argmax()
        lab[miss] = out
    return lab.astype(int)


def conf(disease, outcome="death"):
    F = pickle.load(open(OUT / f"{disease}_{outcome}_frozen.pkl", "rb"))
    g = by_key(pd.read_parquet(DER / f"cells_{disease}_conf.parquet"), outcome)
    lab = assign(F, g["key"].to_numpy())
    desc = describe(g, lab)
    tot_pos, tot = g["pos"].sum(), g["pos"].sum() + g["neg"].sum(); p0 = tot_pos / tot
    den = np.array([(g["pos"][lab == k].sum() + g["neg"][lab == k].sum()) for k in desc["mode"]])
    desc["known_outcome"] = den
    desc["rr"] = (desc["events"] / den) / p0
    se = np.sqrt(1 / np.maximum(desc["events"], 0.5) - 1 / den + 1 / tot_pos - 1 / tot)
    desc["rr_lo"], desc["rr_hi"] = desc["rr"] * np.exp(-1.96 * se), desc["rr"] * np.exp(1.96 * se)
    desc["share_of_events"] = desc["events"] / tot_pos
    desc["E1"] = (desc["rr"] >= 3) & (desc["rr_lo"] > 2)
    desc.to_csv(OUT / f"{disease}_{outcome}_conf_modes.csv", index=False)
    m = desc[desc["mode"] >= 0]
    pairs = []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            a, b = m.iloc[i], m.iloc[j]
            dif = (a[ITEMS + ["age60plus"]] - b[ITEMS + ["age60plus"]]).astype(float).abs()
            pairs.append({"a": int(a["mode"]), "b": int(b["mode"]), "max_diff": dif.max(), "item": dif.idxmax(), "distinct": dif.max() >= 0.30})
    pairs = pd.DataFrame(pairs); pairs.to_csv(OUT / f"{disease}_{outcome}_conf_pairs.csv", index=False)
    ok = m[m["E1"]]["mode"].tolist()
    e2 = len(ok) >= 2 and bool(pairs[pairs["a"].isin(ok) & pairs["b"].isin(ok)]["distinct"].all())
    res = {"disease": disease, "outcome": outcome, "overall_risk_per_1000": 1000 * p0, "modes": int(len(m)),
           "modes_meeting_E1": int(len(ok)), "A1_E1_all_modes": bool(m["E1"].all()) if len(m) else False, "A1_E2": e2,
           "positive": bool(len(m) and m["E1"].all() and e2),
           "share_of_events_in_modes": float(m["share_of_events"].sum()), "patient_share_in_modes": float(m["share"].sum())}
    (OUT / f"{disease}_{outcome}_conf_result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    pd.set_option("display.width", 250)
    print(desc[["mode", "patients", "share", "events", "risk_per_1000", "rr", "rr_lo", "rr_hi", "share_of_events", "E1", "age60plus", "n_symptoms", "n_comorbid"]].round(3).to_string(index=False))
    print(pairs.round(3).to_string(index=False))


if __name__ == "__main__":
    {"dev": dev, "conf": conf}[sys.argv[1]](sys.argv[2], *(sys.argv[3:4]))
