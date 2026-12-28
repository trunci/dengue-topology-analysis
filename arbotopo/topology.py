"""0-dimensional superlevel-set persistence (merge tree) of a scalar field on a graph.

Sweep the field from high to low. A node with no already-visited neighbour starts a
component (a *peak* / outbreak focus). A node whose visited neighbours lie in two or
more components is a *saddle*: the pass through which those foci merge. By the elder
rule the younger component dies there; its persistence = peak height − saddle height.
Persistence measures how prominent a focus is, so thresholding it removes noise-level
features without an arbitrary case-count cut-off.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import numpy as np
import pandas as pd


@dataclass
class MergeTree:
    f: np.ndarray            # field value per node
    comp: np.ndarray         # node -> component id (= index of its peak node) at insertion
    parent: np.ndarray       # peak node -> peak node of the component it merged into (-1 = root)
    pers: np.ndarray         # peak node -> persistence (inf for global max; nan if not a peak)
    saddle_of: np.ndarray    # peak node -> saddle node where it died (-1)
    saddle_pers: np.ndarray  # node -> max persistence of a merge occurring at this node (0 if none)

    def peaks(self, tau: float) -> np.ndarray:
        return np.flatnonzero(np.nan_to_num(self.pers, nan=-1.0) >= tau)

    def bridges(self, tau: float) -> np.ndarray:
        return np.flatnonzero(self.saddle_pers >= tau)

    def basins(self, tau: float) -> np.ndarray:
        """Node -> peak of its basin after cancelling all features with persistence < tau."""
        root = np.arange(len(self.f))
        peaks = np.flatnonzero(~np.isnan(self.pers))
        for p in peaks[np.argsort(-self.f[peaks], kind="stable")]:   # parents are always higher
            if self.pers[p] < tau and self.parent[p] >= 0:
                root[p] = root[self.parent[p]]
        return root[self.comp]


def merge_tree(f: np.ndarray, nbrs: list[np.ndarray]) -> MergeTree:
    n = len(f)
    order = np.lexsort((np.arange(n), -f))            # descending f, ties by index
    uf = np.full(n, -1)                               # union-find over nodes; root = peak node
    comp = np.full(n, -1); parent = np.full(n, -1)
    pers = np.full(n, np.nan); saddle_of = np.full(n, -1); saddle_pers = np.zeros(n)

    def find(a):
        r = a
        while uf[r] != r:
            r = uf[r]
        while uf[a] != r:
            uf[a], a = r, uf[a]
        return r

    for v in order:
        roots = {find(u) for u in nbrs[v] if uf[u] >= 0}
        if not roots:
            uf[v] = v; comp[v] = v; pers[v] = np.inf
            continue
        elder = max(roots, key=lambda r: (f[r], -r))
        uf[v] = elder; comp[v] = elder
        for r in roots:
            if r != elder:
                p = f[r] - f[v]
                pers[r] = p; parent[r] = elder; saddle_of[r] = v; uf[r] = elder
                saddle_pers[v] = max(saddle_pers[v], p)
    return MergeTree(f, comp, parent, pers, saddle_of, saddle_pers)


def hop_distance(sources: np.ndarray, nbrs: list[np.ndarray], n: int, cap: int = 30) -> np.ndarray:
    d = np.full(n, cap, dtype=float)
    q = deque()
    for s in sources:
        d[s] = 0; q.append(s)
    while q:
        v = q.popleft()
        if d[v] >= cap:
            continue
        for u in nbrs[v]:
            if d[u] > d[v] + 1:
                d[u] = d[v] + 1; q.append(u)
    return d


def eb_rate(cases: np.ndarray, pop: np.ndarray) -> np.ndarray:
    """Marshall (1991) global empirical-Bayes smoothed rate (cases per person)."""
    tot = cases.sum()
    if tot == 0:
        return np.zeros_like(pop, dtype=float)
    m = tot / pop.sum()
    r = cases / pop
    s2 = (pop * (r - m) ** 2).sum() / pop.sum()
    a = max(s2 - m / pop.mean(), 0.0)
    w = a / (a + m / pop) if a > 0 else np.zeros_like(pop, dtype=float)
    return w * r + (1 - w) * m


def field(cases: np.ndarray, pop: np.ndarray) -> np.ndarray:
    """Scalar field: log10(1 + EB-smoothed incidence per 100,000)."""
    return np.log10(1.0 + 1e5 * eb_rate(cases, pop))


def node_features(cases, pop, nbrs, tau: float, n_boot: int = 0, rng=None) -> pd.DataFrame:
    """Topological descriptors of every node for one field."""
    n = len(pop)
    f = field(cases, pop)
    mt = merge_tree(f, nbrs)
    basin = mt.basins(tau)
    br, pk = mt.bridges(tau), mt.peaks(tau)
    sizes = np.bincount(basin, minlength=n)
    frontier = np.array([np.any(basin[nbrs[v]] != basin[v]) for v in range(n)])
    out = pd.DataFrame({
        "f": f,
        "is_bridge": np.isin(np.arange(n), br).astype(float),
        "bridge_pers": np.where(mt.saddle_pers >= tau, mt.saddle_pers, 0.0),
        "is_peak": np.isin(np.arange(n), pk).astype(float),
        "d_bridge": hop_distance(br, nbrs, n),
        "d_peak": hop_distance(pk, nbrs, n),
        "basin_peak_f": f[basin],
        "depth": f[basin] - f,
        "basin_size": np.log10(sizes[basin]),
        "frontier": frontier.astype(float),
        "n_bridges": float(len(br)), "n_peaks": float(len(pk)),
    })
    if n_boot:
        rng = rng or np.random.default_rng(0)
        lam = eb_rate(cases, pop) * pop
        freq = np.zeros(n)
        for _ in range(n_boot):
            b = merge_tree(field(rng.poisson(lam).astype(float), pop), nbrs).bridges(tau)
            hit = np.zeros(n, bool); hit[b] = True
            for v in b:                      # a bridge may shift by one municipality
                hit[nbrs[v]] = True
            freq += hit
        out["bridge_stability"] = freq / n_boot
    return out
