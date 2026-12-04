#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for arm in spark_tutorrl base; do
    scripts/run_evaluated_arm.sh "$arm"
done
