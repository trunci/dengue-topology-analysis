"""Geography: municipality mesh, contiguity graph, centroids, radiation-model mobility."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
from scipy.spatial import cKDTree
from .panels import RAW, DER, population


@lru_cache(maxsize=1)
def mesh() -> gpd.GeoDataFrame:
    g = gpd.read_file(RAW / "malha_municipios.geojson")
    g["ibge"] = g["codarea"].astype(str).str[:6].astype(np.int64)
    g = g[["ibge", "geometry"]].set_index("ibge").sort_index()
    g["geometry"] = g.geometry.buffer(0)
    return g


@lru_cache(maxsize=1)
def nodes() -> pd.DataFrame:
    """One row per municipality: pop, centroid (km, equal-area-ish projection), UF."""
    g = mesh()
    proj = g.to_crs("ESRI:102033")            # South America Albers Equal Area
    c = proj.geometry.centroid
    df = pd.DataFrame({"x": c.x / 1000.0, "y": c.y / 1000.0,
                       "area_km2": proj.geometry.area / 1e6}, index=g.index)
    df["pop"] = population().reindex(df.index)
    df = df[df["pop"].notna() & (df["pop"] > 0)]
    df["uf"] = df.index // 10000
    return df


@lru_cache(maxsize=1)
def contiguity() -> nx.Graph:
    """Queen contiguity between municipalities; islands attached to nearest centroid."""
    cache = DER / "contiguity.parquet"
    nd = nodes()
    if cache.exists():
        e = pd.read_parquet(cache)
    else:
        g = mesh().loc[nd.index].to_crs("ESRI:102033")
        geom = g.geometry.buffer(250)          # 250 m tolerance for simplified mesh slivers
        sidx = geom.sindex
        a, b = sidx.query(geom, predicate="intersects")
        m = a < b
        e = pd.DataFrame({"u": g.index[a[m]], "v": g.index[b[m]]})
        G = nx.Graph(); G.add_nodes_from(nd.index); G.add_edges_from(e.itertuples(index=False))
        # connect every non-giant component to its nearest outside centroid
        xy = nd[["x", "y"]].to_numpy(); idx = {n: i for i, n in enumerate(nd.index)}
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        extra = []
        for comp in comps[1:]:
            rest = np.array([i for n, i in idx.items() if n not in comp])
            tree = cKDTree(xy[rest])
            best = min(((tree.query(xy[idx[n]])[0], n, nd.index[rest[tree.query(xy[idx[n]])[1]]]) for n in comp))
            extra.append((best[1], best[2]))
        e = pd.concat([e, pd.DataFrame(extra, columns=["u", "v"])], ignore_index=True)
        e.to_parquet(cache, index=False)
    G = nx.Graph(); G.add_nodes_from(nd.index); G.add_edges_from(e.itertuples(index=False))
    return G


def radiation_flows(k: int = 60) -> pd.DataFrame:
    """Radiation model (Simini et al. 2012), parameter-free, on the k nearest neighbours.

    T_ij ∝ m_i * m_i n_j / ((m_i + s_ij)(m_i + n_j + s_ij)), s_ij = population within
    radius d_ij of i excluding i and j. Returned as probability p_ij (rows sum ≤ 1).
    """
    cache = DER / f"radiation_k{k}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    nd = nodes(); xy = nd[["x", "y"]].to_numpy(); pop = nd["pop"].to_numpy()
    tree = cKDTree(xy)
    dist, nb = tree.query(xy, k=k + 1)
    rows = []
    for i in range(len(nd)):
        j, d = nb[i, 1:], dist[i, 1:]
        s = np.concatenate([[0.0], np.cumsum(pop[j])[:-1]])     # pop closer than j
        m, n = pop[i], pop[j]
        p = m * n / ((m + s) * (m + n + s))
        rows.append(pd.DataFrame({"src": nd.index[i], "dst": nd.index[j], "p": p, "km": d}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(cache, index=False)
    return out


if __name__ == "__main__":
    nd = nodes(); G = contiguity()
    print("nodes", len(nd), "pop", f"{nd['pop'].sum():,.0f}")
    print("contiguity edges", G.number_of_edges(), "mean deg", 2 * G.number_of_edges() / len(G),
          "components", nx.number_connected_components(G), "isolates", nx.number_of_isolates(G))
    r = radiation_flows(); print("radiation", len(r), r.groupby("src")["p"].sum().describe().round(3).to_dict())
