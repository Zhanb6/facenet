#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/zhony/Downloads/NightDiplome/facenet"
cd "$PROJECT_DIR"

for RUN_NUMBER in 2 3; do
  echo "=============================="
  echo "Starting repeat run $RUN_NUMBER"
  echo "=============================="

  ./scripts/run_energy_measurement.sh mobilefacenet "$RUN_NUMBER"
  ./scripts/run_energy_measurement.sh efficientnet_lite0 "$RUN_NUMBER"
  ./scripts/run_energy_measurement.sh facenet "$RUN_NUMBER"
done
