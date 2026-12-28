"""Build weekly municipality panels and import-flow tables from SINAN microdata."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DER = ROOT / "data" / "raw", ROOT / "data" / "derived"
COLS = ["ID_MN_RESI", "COMUNINF", "TPAUTOCTO", "CLASSI_FIN", "SEM_PRI"]
DISEASES = {  # SINAN CLASSI_FIN: 5 = discarded for dengue/chik
    "dengue": {"prefix": "DENG", "discarded": {5}, "years": range(2014, 2027)},
    "chikungunya": {"prefix": "CHIK", "discarded": {5}, "years": range(2015, 2027)},
}


def load_year(disease: str, year: int) -> pd.DataFrame:
    spec = DISEASES[disease]
    p = RAW / f"{spec['prefix']}BR{str(year)[-2:]}.csv"
    df = pd.read_csv(p, usecols=lambda c: c in COLS, low_memory=False)
    for c in COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n_raw = len(df)
    df = df[~df["CLASSI_FIN"].isin(spec["discarded"])]          # probable cases
    df = df[df["ID_MN_RESI"].notna() & (df["ID_MN_RESI"] > 110000)]
    df["ibge"] = df["ID_MN_RESI"].astype(np.int64)
    sem = df["SEM_PRI"]
    df = df[(sem // 100 == year) & (sem % 100).between(1, 53)].copy()
    df["week"] = (df["SEM_PRI"] % 100).astype(int)
    df.attrs["n_raw"] = n_raw
    return df


def build(disease: str):
    weekly, flows, meta = [], [], []
    for y in DISEASES[disease]["years"]:
        df = load_year(disease, y)
        w = df.groupby(["ibge", "week"]).size().rename("cases").reset_index()
        w.insert(0, "year", y)
        weekly.append(w)
        imp = df[(df["TPAUTOCTO"] == 2) & (df["COMUNINF"] > 110000)]
        imp = imp[imp["COMUNINF"].astype(np.int64) != imp["ibge"]]
        f = (imp.assign(src=imp["COMUNINF"].astype(np.int64))
                .groupby(["src", "ibge"]).size().rename("n").reset_index()
                .rename(columns={"ibge": "dst"}))
        f.insert(0, "year", y)
        flows.append(f)
        meta.append({"disease": disease, "year": y, "notifications": df.attrs["n_raw"],
                     "probable": len(df), "municipalities": df["ibge"].nunique(),
                     "imported_with_source": int(f["n"].sum()), "max_week": int(df["week"].max())})
        print(meta[-1])
    DER.mkdir(parents=True, exist_ok=True)
    pd.concat(weekly).to_parquet(DER / f"{disease}_weekly.parquet", index=False)
    pd.concat(flows).to_parquet(DER / f"{disease}_flows.parquet", index=False)
    return meta


def population() -> pd.Series:
    """Census 2022 resident population, indexed by 6-digit IBGE code."""
    d = json.loads((RAW / "pop2022.json").read_text())[1:]
    s = pd.Series({int(r["D1C"][:6]): float(r["V"]) for r in d if r["V"].isdigit()})
    return s.rename("pop")


if __name__ == "__main__":
    allm = []
    for d in DISEASES:
        allm += build(d)
    pd.DataFrame(allm).to_csv(ROOT / "results" / "panel_summary.csv", index=False)
