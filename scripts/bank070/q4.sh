#!/bin/sh
# 네 번째 대기열(두 번째 대기열을 대신함): 요일 없는 그래프 조건 → 전체 특성 그래프 → 070 → 설계 요소
cd /content/deep
O=/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab
R="python -u scripts/bank070/run_lab.py --out $O"
export PYTHONPATH=src
$R --data /content/wk/wk1212_012A --groups graph_nw enc_full >> $O/log_e.txt 2>&1
$R --data /content/wk/wk1212_070A --groups enc_full graph_nw >> $O/log_e.txt 2>&1
$R --data /content/wk/wk1212_012A --groups design_nw >> $O/log_e.txt 2>&1
echo Q4_DONE >> $O/log_e.txt
