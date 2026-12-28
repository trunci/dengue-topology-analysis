"""
Download SINAN arbovirus microdata (dengue, chikungunya, zika) into data/raw/.

Sources (public, no login):
  * dengue, chikungunya — OpenDataSUS S3 CSVs
  * zika                — DataSUS FTP .dbc (FINAIS for closed years, PRELIM otherwise)
  * municipality names  — IBGE localidades API

Usage:
    python fetch_data.py                       # 2023-2026, all diseases
    python fetch_data.py --years 2025 2026 --diseases dengue
"""
import argparse
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"
S3 = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SINAN/{folder}/csv/{stem}.csv.zip"
FTP = "ftp://ftp.datasus.gov.br/dissemin/publicos/SINAN/DADOS/{stage}/{stem}.dbc"
IBGE = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
CSV_SOURCES = {"dengue": ("Dengue", "DENG"), "chikungunya": ("Chikungunya", "CHIK")}


def get(url: str, dest: Path) -> bool:
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except (urllib.error.URLError, OSError):
        dest.unlink(missing_ok=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    ap.add_argument("--diseases", nargs="+", default=["dengue", "chikungunya", "zika"])
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if a.force or not (RAW / "ibge_municipios.json").exists():
        print("ibge names:", "ok" if get(IBGE, RAW / "ibge_municipios.json") else "FAILED")

    for d in a.diseases:
        for y in a.years:
            yy = str(y)[-2:]
            if d in CSV_SOURCES:
                folder, prefix = CSV_SOURCES[d]
                stem = f"{prefix}BR{yy}"
                out = RAW / f"{stem}.csv"
                if out.exists() and not a.force:
                    print(stem, "cached"); continue
                z = RAW / f"{stem}.csv.zip"
                if get(S3.format(folder=folder, stem=stem), z):
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(RAW)
                    z.unlink()
                    print(stem, "ok")
                else:
                    print(stem, "NOT AVAILABLE")
            elif d == "zika":
                stem = f"ZIKABR{yy}"
                out = RAW / f"{stem}.dbc"
                if out.exists() and not a.force:
                    print(stem, "cached"); continue
                ok = get(FTP.format(stage="FINAIS", stem=stem), out) or \
                    get(FTP.format(stage="PRELIM", stem=stem), out)
                (RAW / f"{stem}.dbf").unlink(missing_ok=True)
                print(stem, "ok" if ok else "NOT AVAILABLE")
            else:
                print("unknown disease", d)


if __name__ == "__main__":
    main()
