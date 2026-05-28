#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <mobilefacenet|efficientnet_lite0|facenet> <run_number>"
  exit 1
fi

MODEL="$1"
RUN_NUMBER="$2"
PROJECT_DIR="/Users/zhony/Downloads/NightDiplome/facenet"
PYTHON_BIN="$PROJECT_DIR/venv/bin/python"
RESULTS_DIR="$PROJECT_DIR/results"

case "$MODEL" in
  mobilefacenet)
    CHECKPOINT="experiments/mobilefacenet/best.pt"
    ;;
  efficientnet_lite0)
    CHECKPOINT="experiments/efficientnet_lite0/best.pt"
    ;;
  facenet)
    CHECKPOINT="experiments/facenet/best.pt"
    ;;
  *)
    echo "Unknown model: $MODEL"
    exit 1
    ;;
esac

cd "$PROJECT_DIR"
mkdir -p "$RESULTS_DIR"

POWER_FILE="$RESULTS_DIR/power_${MODEL}_run${RUN_NUMBER}.txt"

echo "Refreshing sudo authorization..."
sudo -v

echo "Starting powermetrics -> $POWER_FILE"
sudo powermetrics \
  --samplers cpu_power,gpu_power,ane_power,battery \
  -i 1000 \
  -n 90 \
  -o "$POWER_FILE" &
POWER_PID=$!

# Give powermetrics a moment to begin before the workload starts.
sleep 2

echo "Starting energy benchmark for $MODEL run $RUN_NUMBER"
"$PYTHON_BIN" -m scripts.energy_benchmark \
  --checkpoint "$CHECKPOINT" \
  --pairs-csv data/pairs/test_pairs.csv \
  --device mps \
  --duration-seconds 60 \
  --warmup-seconds 10 \
  --cooldown-seconds 5 \
  --batch-size 1 \
  --output-csv results/energy_benchmark.csv

echo "Waiting for powermetrics to finish..."
wait "$POWER_PID"
echo "Done: $MODEL run $RUN_NUMBER"
