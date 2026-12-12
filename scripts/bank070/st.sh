#!/bin/sh
# Colab 실험 상태 확인: 로그 끝 · GPU · CPU
L=${1:-/content/drive/MyDrive/WhiteEye_weekend_20261212/L01_lab}
for f in $L/log*.txt; do echo "$f $(grep -c ': AP' $f)"; grep ': AP' $f | tail -n 2 | cut -c1-70; grep '!!' $f | tail -n 2 | cut -c1-70; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
uptime; free -m | sed -n 2p
