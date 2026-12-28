"""Patient-level table (inputs at notification + outcomes) from SINAN microdata."""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from .panels import RAW, DER

SYM = ["FEBRE", "MIALGIA", "CEFALEIA", "EXANTEMA", "VOMITO", "NAUSEA", "DOR_COSTAS", "CONJUNTVIT",
       "ARTRITE", "ARTRALGIA", "PETEQUIA_N", "LEUCOPENIA", "LACO", "DOR_RETRO"]
COM = ["DIABETES", "HEMATOLOG", "HEPATOPAT", "RENAL", "HIPERTENSA", "ACIDO_PEPT", "AUTO_IMUNE"]
ITEMS = SYM + COM
OTHER = ["NU_IDADE_N", "CS_SEXO", "CS_GESTANT", "CS_RACA", "CLASSI_FIN", "EVOLUCAO", "HOSPITALIZ",
         "SOROTIPO", "DT_SIN_PRI", "DT_NOTIFIC", "SG_UF", "ID_MN_RESI", "CRITERIO"]
AGE_EDGES = [0, 5, 15, 30, 45, 60, 75, 200]
PREFIX = {"dengue": "DENG", "chikungunya": "CHIK"}


def build_year(disease: str, year: int) -> pd.DataFrame:
    p = RAW / f"{PREFIX[disease]}BR{str(year)[-2:]}.csv"
    out, n_raw, n_prob = [], 0, 0
    for ch in pd.read_csv(p, usecols=lambda c: c in ITEMS + OTHER, low_memory=False, chunksize=1_000_000):
        n_raw += len(ch)
        num = lambda c: pd.to_numeric(ch[c], errors="coerce")
        ch = ch[num("CLASSI_FIN") != 5]
        n_prob += len(ch)
        num = lambda c: pd.to_numeric(ch[c], errors="coerce")
        I = ch[ITEMS].apply(pd.to_numeric, errors="coerce")
        ok = I.isin([1, 2]).all(axis=1)
        a = num("NU_IDADE_N")
        age = np.where(a // 1000 == 4, a % 1000, np.where(a // 1000 < 4, 0, np.nan))
        ok &= pd.Series(age, index=ch.index).between(0, 110) & ch["CS_SEXO"].isin(["M", "F"])
        d = (I[ok] == 1).astype(np.int8)
        d["age"] = age[ok.to_numpy()].astype(np.int16)
        d["age_band"] = np.digitize(d["age"], AGE_EDGES[1:-1]).astype(np.int8)
        d["male"] = (ch.loc[ok, "CS_SEXO"] == "M").astype(np.int8)
        for src, dst in (("EVOLUCAO", "evolucao"), ("CLASSI_FIN", "classi"), ("HOSPITALIZ", "hosp"),
                         ("SOROTIPO", "serotype"), ("CS_RACA", "race"), ("CS_GESTANT", "pregnant"),
                         ("SG_UF", "uf"), ("CRITERIO", "criterio")):
            d[dst] = num(src)[ok].fillna(0).astype(np.int8)
        delay = (pd.to_datetime(ch.loc[ok, "DT_NOTIFIC"], errors="coerce") - pd.to_datetime(ch.loc[ok, "DT_SIN_PRI"], errors="coerce")).dt.days
        d["delay"] = delay.clip(-1, 60).fillna(-1).astype(np.int8)
        d["year"] = np.int16(year)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(DER / f"patients_{disease}_{year}.parquet", index=False)
    return {"disease": disease, "year": year, "notifications": n_raw, "probable": n_prob, "cohort": len(d),
            "deaths": int((d.evolucao == 2).sum()), "cured": int((d.evolucao == 1).sum()),
            "severe": int((d.classi == 12).sum()), "warning": int((d.classi == 11).sum()),
            "hosp_yes": int((d.hosp == 1).sum()), "hosp_no": int((d.hosp == 2).sum()),
            "serotyped": int(d.serotype.between(1, 4).sum())}


if __name__ == "__main__":
    rows = []
    for dis, years in (("dengue", range(2014, 2027)), ("chikungunya", range(2017, 2027))):
        for y in years:
            rows.append(build_year(dis, y)); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(DER.parents[1] / "results" / "phenotypes" / "cohort_flow.csv", index=False)
