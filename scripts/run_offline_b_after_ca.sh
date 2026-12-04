#!/usr/bin/env bash
# Companion to the already-running four-card C/A queue. A separate checkout
# keeps B's trainer, tracking ID, and optimizer checkpoints isolated.
set -euo pipefail
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
run="$root/formal-cba"
code=$(cd "$(dirname "$0")/.." && pwd -P)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export SPARK_CLASSROOM_GPUS=0,1,2,3
export SPARK_OFFLINE_C_ARCHIVE="$root/classroom-archive/c-formal-20261204"
[[ "$code" == "$run/code-offline-b" ]] || { echo "Use the isolated B checkout" >&2; exit 2; }
[[ ! -f "$run/offline-b.finished" ]] || exit 0
echo "Waiting for C and A training/evaluation chain; GPU allocation begins after both finish."
until [[ -f "$run/spark_tutorrl.finished" && -f "$run/base.finished" ]]; do sleep 30; done
exec 8>"$run/cba.lock"
flock 8
[[ ! -f "$run/offline-b.finished" ]] || exit 0
cd "$code"
export TRAIN_PYTHON="$run/trainenv/bin/python" SCREEN_ROOT="$root"
export PATH="$run/trainenv/bin:$HOME/miniconda3/envs/luobo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export EVAL_EXTERNAL="$root/datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl"
export TUTORRL_ROLLOUT_PYTHON="$root/mixed-screen/venv/bin/python"
export SPARK_NATIVE_TEACHER_PYTHON="$TRAIN_PYTHON"
export SPARK_REF_CPU_OFFLOAD=1 SPARK_TRAIN_MEMORY_LEVEL=2 SPARK_FORMAL_RESUME=1
export DS_SKIP_CUDA_CHECK=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export WANDB_MODE=disabled HF_ENDPOINT=https://hf-mirror.com HF_HOME="$run/hf"
unset TUTOR_EVAL_API_KEY OPENAI_API_KEY
"$SPARK_OFFLINE_C_ARCHIVE/archive.sh"
[[ -f "$SPARK_OFFLINE_C_ARCHIVE/curve/000300.json" ]]
# Attach the training method to the same export that will hold B's blinded tests.
"$TRAIN_PYTHON" - <<'PYMETA'
import os
from pathlib import Path
from tutor_eval.io import save
root = Path(os.environ["SCREEN_ROOT"])
archive = Path(os.environ["SPARK_OFFLINE_C_ARCHIVE"])
save(root / "tutor-evaluation/export/spark_grpo_zero/training-method.json", {
    "arm": "B", "method": "offline grouped policy updates on fixed C trajectories",
    "teacher_initialization": "original Spark-X2.6-4B", "source_arm": "C",
    "archive": str(archive), "source_policy_steps": list(range(0, 300, 2)),
    "train_sha256": (archive / "inputs/evaluated-train.sha256").read_text().strip(),
    "student_answer_samples_per_conversation": 8, "judge_penalty": 0,
    "old_logprobs": "B at start of batch", "online_training_rollouts": False,
    "evaluation": "fresh outputs from the trained B checkpoint"
})
PYMETA
track=spark-offline-b-swanlab
if ! systemctl --user is-active --quiet "$track"; then
  systemd-run --user --collect --unit="$track" --setenv="CUDA_VISIBLE_DEVICES=" \
    --setenv="SWANLAB_ROOT=${SWANLAB_ROOT:-$HOME}" --setenv="SPARK_OFFLINE_C_ARCHIVE=$SPARK_OFFLINE_C_ARCHIVE" \
    --property=Restart=on-failure --property=RestartSec=60s \
    "$HOME/miniconda3/envs/luobo/bin/python" -u "$code/scripts/swanlab_curve.py" spark_grpo_zero
fi
echo "$(date -Is) START offline B from original Spark, GPU=$CUDA_VISIBLE_DEVICES, archive=$SPARK_OFFLINE_C_ARCHIVE"
bash scripts/run_evaluated_arm.sh spark_grpo_zero
touch "$run/offline-b.finished"
echo "$(date -Is) FINISHED B training and evaluation"
