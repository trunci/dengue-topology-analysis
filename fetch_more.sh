#!/bin/sh
# Extra sources for the cross-disease analysis (arbotopo/landscape.py). Public, no login.
set -e
cd "$(dirname "$0")/data/raw"
mkdir -p sinan_other srag
FTP=ftp://ftp.datasus.gov.br/dissemin/publicos/SINAN/DADOS
for d in LEPT LEIV MENI FMAC; do
  for y in 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26; do
    f=sinan_other/${d}BR$y.dbc
    [ -s "$f" ] || curl -sf -o "$f" "$FTP/FINAIS/${d}BR$y.dbc" || curl -sf -o "$f" "$FTP/PRELIM/${d}BR$y.dbc" || rm -f "$f"
  done
done
# SIVEP-Gripe file names carry their release date; these are the releases analysed.
S3=https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG
for p in 2019/INFLUD19-23-03-2026 2020/INFLUD20-23-03-2026 2021/INFLUD21-23-03-2026 2022/INFLUD22-23-03-2026 \
         2023/INFLUD23-23-03-2026 2024/INFLUD24-23-03-2026 2025/INFLUD25-07-12-2026 2026/INFLUD26-07-12-2026; do
  y=${p%%/*}; [ -s "srag/INFLUD$y.csv" ] || curl -sf --retry 3 -o "srag/INFLUD$y.csv" "$S3/$p.csv"
done
