#!/bin/sh
# 첫 대기열(이어서 실행): 기준선 · 학습 방식. 012 → 070
cd /content/deep
O=/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab
export PYTHONPATH=src
python -u scripts/bank070/run_lab.py --out $O --data /content/wk/wk1212_012A /content/wk/wk1212_070A --groups ref recipe >> $O/log.txt 2>&1
echo QUEUE1_DONE >> $O/log.txt
