#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${EVAL_OUT:-${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}/tutor-evaluation}
arms=(base spark_grpo_zero spark_tutorrl)
bundles=()
for arm in "${arms[@]}"; do
    EVAL_DEFER_GLM=1 scripts/run_evaluated_arm.sh "$arm"
    bundles+=("$out/export/$arm/socraticmath.jsonl.gz")
done
# One GLM load for all arms. Mac grading can start as soon as an arm is exported.
exec "${TRAIN_PYTHON:-python}" -m tutor_eval grade glm "${bundles[@]}" --out "$out"
