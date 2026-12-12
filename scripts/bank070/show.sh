#!/bin/sh
# 사용: sh show.sh 012  — 상태와 짝 비교를 짧게 출력
O=/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab
cd /content/deep && sh scripts/bank070/st.sh
PYTHONPATH=src python scripts/bank070/compare_lab.py --boot 1000 --out $O --data /content/wk/wk1212_${1}A > /tmp/cmp.txt 2>&1 || tail -n 5 /tmp/cmp.txt
python - "$O/pairs_$1.csv" <<'P'
import csv, sys
for x in csv.DictReader(open(sys.argv[1])):
    print(x['x'], '-', x['base'], x['seeds'], *[round(float(x[k]), 3) for k in ('ap_x', 'ap_base', 'diff', 'seed_min', 'seed_max', 'd3', 'd4', 'd5', 'boot_lo', 'boot_hi', 'p_holm')], x['verdict'])
P
echo "-- 조건 시드 끝 다른날로고름 최고 고른횟수 전체횟수 d3 d4 d5 시드최소 시드최대"
python scripts/bank070/curve_lab.py --out $O --bank $1
