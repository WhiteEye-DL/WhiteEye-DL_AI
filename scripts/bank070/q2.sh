#!/bin/sh
# 두 번째 대기열(첫 대기열과 조건이 겹치지 않음). 012 그래프 · 공식 설정 · 불균형 · 최적화 → 070 그래프
cd /content/deep
O=/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab
R="python -u scripts/bank070/run_lab.py --out $O"
export PYTHONPATH=src
$R --data /content/wk/wk1212_012A --groups enc_tx official enc_full enc_design imbalance optim >> $O/log_b.txt 2>&1
$R --data /content/wk/wk1212_070A --groups enc_tx enc_full >> $O/log_b.txt 2>&1
echo QUEUE2_DONE >> $O/log_b.txt
