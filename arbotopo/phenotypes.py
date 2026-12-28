"""Mapper phenotypes on weighted clinical profiles, with LCA / k-means comparators."""
from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from .patients import ITEMS
from .panels import DER

NI = len(ITEMS)          # 21 binary items
NB = 7                   # age bands
MINW = 50.0


# ------------------------------------------------------------------ data -----
def load(disease: str, years) -> pd.DataFrame:
    """Aggregate patients to cells: (profile key, male, year) with outcome counts."""
    out = []
    for y in years:
        p = DER / f"patients_{disease}_{y}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        if d.empty:
            continue
        bits = np.zeros(len(d), dtype=np.int64)
        for i, c in enumerate(ITEMS):
            bits |= d[c].to_numpy(np.int64) << i
        d["key"] = bits * 8 + d["age_band"].to_numpy(np.int64)
        g = d.groupby(["key", "male"]).agg(
            n=("year", "size"), death=("evolucao", lambda s: (s == 2).sum()), cure=("evolucao", lambda s: (s == 1).sum()),
            severe=("classi", lambda s: (s == 12).sum()), nonsevere=("classi", lambda s: s.isin([10, 11]).sum()),
            hosp=("hosp", lambda s: (s == 1).sum()), nohosp=("hosp", lambda s: (s == 2).sum())).reset_index()
        g["year"] = y
        out.append(g)
    return pd.concat(out, ignore_index=True)


def unpack(keys: np.ndarray) -> np.ndarray:
    """keys -> matrix [21 items, age_band]."""
    bits, band = keys >> 3, keys & 7
    M = ((bits[:, None] >> np.arange(NI)[None, :]) & 1).astype(float)
    return np.column_stack([M, band.astype(float)])


# ---------------------------------------------------------------- mapper -----
def lens_fit(V, w):
    mu = np.average(V, axis=0, weights=w)
    sd = np.sqrt(np.average((V - mu) ** 2, axis=0, weights=w)); sd[sd == 0] = 1
    Z = (V - mu) / sd
    C = (Z * w[:, None]).T @ Z / w.sum()
    val, vec = np.linalg.eigh(C)
    comps = vec[:, ::-1][:, :2]
    for j in range(2):                                   # fix sign for reproducibility
        if comps[np.argmax(np.abs(comps[:, j])), j] < 0:
            comps[:, j] *= -1
    return {"mu": mu, "sd": sd, "comps": comps, "explained": val[::-1][:2] / val.sum()}


def lens_apply(L, V):
    return ((V - L["mu"]) / L["sd"]) @ L["comps"]


def wrank(x, w):
    o = np.argsort(x, kind="stable"); cw = np.cumsum(w[o]); r = np.empty(len(x))
    r[o] = (cw - 0.5 * w[o]) / cw[-1]
    return r


def lattice_dbscan(keys, w, minw=MINW):
    """DBSCAN with L1 radius 1 on the profile lattice (one item flip or one age-band step)."""
    o = np.argsort(keys); k = keys[o]; ww = w[o]; n = len(k)
    rows, cols = [], []
    cand = [k ^ (1 << (b + 3)) for b in range(NI)]
    band = k & 7
    cand.append(np.where(band < NB - 1, k + 1, -1)); cand.append(np.where(band > 0, k - 1, -1))
    for nk in cand:
        pos = np.searchsorted(k, nk); pos[pos >= n] = n - 1
        hit = k[pos] == nk
        rows.append(np.flatnonzero(hit)); cols.append(pos[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    core = (A @ ww + ww) >= minw
    lab = np.full(n, -1)
    if core.any():
        ci = np.flatnonzero(core)
        _, cl = connected_components(A[ci][:, ci], directed=False)
        lab[ci] = cl
        B = A[:, ci].tocsr()                             # border points -> any adjacent core cluster
        for i in np.flatnonzero(~core):
            nb = B.indices[B.indptr[i]:B.indptr[i + 1]]
            if len(nb):
                lab[i] = cl[nb[np.argmax(ww[ci][nb])]]
    out = np.full(n, -1); out[o] = lab
    return out


def mapper(keys, w, L, n_int=12, overlap=0.4, seed=0, min_share=0.001):
    """Return phenotype label per profile (and the Mapper graph)."""
    V = unpack(keys); X = lens_apply(L, V)
    R = np.column_stack([wrank(X[:, 0], w), wrank(X[:, 1], w)])
    step = 1.0 / n_int; half = step * (1 + overlap) / 2
    centers = (np.arange(n_int) + 0.5) * step
    G = nx.Graph(); members = []
    node_of = [[] for _ in range(len(keys))]
    for a in centers:
        ia = np.abs(R[:, 0] - a) <= half
        for b in centers:
            idx = np.flatnonzero(ia & (np.abs(R[:, 1] - b) <= half))
            if len(idx) == 0:
                continue
            lab = lattice_dbscan(keys[idx], w[idx])
            for c in np.unique(lab[lab >= 0]):
                m = idx[lab == c]; nid = len(members); members.append(m)
                G.add_node(nid, weight=float(w[m].sum()), size=len(m), cx=a, cy=b)
                for i in m:
                    node_of[i].append(nid)
    shared = {}
    for i, ns in enumerate(node_of):
        for x in range(len(ns)):
            for y in range(x + 1, len(ns)):
                shared[(ns[x], ns[y])] = shared.get((ns[x], ns[y]), 0.0) + w[i]
    G.add_weighted_edges_from((u, v, s) for (u, v), s in shared.items())
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed, resolution=1.0)
    comm_of = {n: ci for ci, cs in enumerate(comms) for n in cs}
    lab = np.full(len(keys), -1)
    for i, ns in enumerate(node_of):
        if ns:
            cnt = {}
            for nd in ns:
                cnt[comm_of[nd]] = cnt.get(comm_of[nd], 0.0) + G.nodes[nd]["weight"]
            lab[i] = max(cnt, key=cnt.get)
    lab = consolidate(keys, w, lab, min_share)
    return lab, G, comm_of


def consolidate(keys, w, lab, min_share):
    """Merge tiny groups and noise profiles into the nearest (L1) retained group; relabel by size."""
    tot = w.sum()
    sizes = pd.Series(w).groupby(lab).sum()
    keep = [g for g in sizes.index if g >= 0 and sizes[g] / tot >= min_share]
    ok = np.isin(lab, keep)
    if ok.any() and (~ok).any():
        V = unpack(keys)
        nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(V[ok])
        lab = lab.copy(); lab[~ok] = lab[ok][nn.kneighbors(V[~ok], return_distance=False)[:, 0]]
    order = pd.Series(w).groupby(lab).sum().sort_values(ascending=False).index
    remap = {g: i for i, g in enumerate(order)}
    return np.array([remap[g] for g in lab])


def assign_new(keys_ref, lab_ref, keys_new):
    """Phenotype for arbitrary profiles: exact match, else nearest reference profile."""
    s = pd.Series(lab_ref, index=keys_ref)
    out = s.reindex(keys_new).to_numpy(dtype=float, copy=True)
    miss = np.isnan(out)
    if miss.any():
        nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(unpack(keys_ref))
        out[miss] = lab_ref[nn.kneighbors(unpack(keys_new[miss]), return_distance=False)[:, 0]]
    return out.astype(int)


# ----------------------------------------------------------- comparators -----
def lca(keys, w, K, seed=0, n_init=5, n_iter=200):
    """Latent class analysis: Bernoulli items + categorical age band, EM on weighted profiles."""
    V = unpack(keys); Xb = V[:, :NI]; band = V[:, NI].astype(int)
    Xa = np.eye(NB)[band]
    rng = np.random.default_rng(seed); best = (-np.inf, None)
    for _ in range(n_init):
        R = rng.dirichlet(np.ones(K), size=len(keys))
        for it in range(n_iter):
            Nk = (R * w[:, None]).sum(0) + 1e-9
            pi = Nk / Nk.sum()
            th = np.clip((R * w[:, None]).T @ Xb / Nk[:, None], 1e-4, 1 - 1e-4)
            ph = np.clip((R * w[:, None]).T @ Xa / Nk[:, None], 1e-6, None); ph /= ph.sum(1, keepdims=True)
            ll = Xb @ np.log(th).T + (1 - Xb) @ np.log(1 - th).T + Xa @ np.log(ph).T + np.log(pi)
            m = ll.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(ll - m).sum(1))
            Rn = np.exp(ll - lse[:, None])
            if it > 5 and np.abs(Rn - R).max() < 1e-5:
                R = Rn; break
            R = Rn
        tot = float((w * lse).sum())
        if tot > best[0]:
            best = (tot, {"pi": pi, "th": th, "ph": ph})
    return best[1]


def lca_assign(model, keys):
    V = unpack(keys); Xb = V[:, :NI]; Xa = np.eye(NB)[V[:, NI].astype(int)]
    ll = Xb @ np.log(model["th"]).T + (1 - Xb) @ np.log(1 - model["th"]).T + Xa @ np.log(model["ph"]).T + np.log(model["pi"])
    return ll.argmax(1)


def kmeans_fit(keys, w, K, L, seed=0):
    Z = (unpack(keys) - L["mu"]) / L["sd"]
    return KMeans(K, n_init=5, random_state=seed).fit(Z, sample_weight=w)


def kmeans_assign(km, keys, L):
    return km.predict((unpack(keys) - L["mu"]) / L["sd"])


def weighted_ari(a, b, w):
    t = pd.crosstab(a, b, values=w, aggfunc="sum").fillna(0).to_numpy()
    n = t.sum(); c2 = lambda x: x * (x - 1) / 2
    s = c2(t).sum(); sa = c2(t.sum(1)).sum(); sb = c2(t.sum(0)).sum()
    e = sa * sb / c2(n)
    return float((s - e) / (0.5 * (sa + sb) - e))
