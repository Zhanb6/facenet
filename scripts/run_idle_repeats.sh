#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/zhony/Downloads/NightDiplome/facenet"
cd "$PROJECT_DIR"
mkdir -p results

sudo -v
for RUN_NUMBER in 2 3; do
  echo "Starting idle baseline run $RUN_NUMBER"
  sudo powermetrics \
    --samplers cpu_power,gpu_power,ane_power,battery \
    -i 1000 \
    -n 60 \
    -o "results/power_idle_run${RUN_NUMBER}.txt"
  echo "Done idle baseline run $RUN_NUMBER"
done
