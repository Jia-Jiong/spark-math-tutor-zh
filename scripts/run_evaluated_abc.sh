#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for arm in base spark_grpo_zero spark_tutorrl; do
    scripts/run_evaluated_arm.sh "$arm"
done
