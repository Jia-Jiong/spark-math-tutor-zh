#!/usr/bin/env bash
set -euo pipefail
arm=${1:?pass base, spark_grpo_zero, or spark_tutorrl}
case "$arm" in base|spark_grpo_zero|spark_tutorrl) ;; *) exit 2 ;; esac
cd "$(dirname "$0")/../MathTutorBench"
for task in scaffolding_generation pedagogy_following scaffolding_generation_hard pedagogy_following_hard; do
    python main.py --tasks "$task.yaml" --provider completion_api \
      --model_args "base_url=${SPARK_EVAL_URL:-http://localhost:8000/v1},api_key=local,model=$arm,is_chat=True,is_thinking=True" --output results
    python reward_model/compute_scaffolding_score.py --data_path "results/generations-$arm-$task.json"
done
