#!/bin/sh
# 다섯 번째 대기열: 새 학습 방식의 신호 감도(E14b) → PNA 실제 라벨(E16)
cd /content/deep
O=/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab
export PYTHONPATH=src
python -u scripts/bank070/run_lab.py --out $O --data /content/wk/wk1212_012A --groups sens pna >> $O/log_f.txt 2>&1
echo Q5_DONE >> $O/log_f.txt
