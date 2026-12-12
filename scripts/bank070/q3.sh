#!/bin/sh
# 세 번째 대기열: 012 양성 수의 검정 감도(E14). 주입 과제라 실제 라벨 성능이 아니다
cd /content/deep
export PYTHONPATH=src
python -u scripts/bank070/run_dl.py --config configs/dl_sens012.yaml --data /content/wk/wk1212_012A --out /content/drive/MyDrive/WhiteEye_weekend_20261212/L02_sens > /content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab/log_sens.txt 2>&1
echo SENS_DONE >> /content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab/log_sens.txt
