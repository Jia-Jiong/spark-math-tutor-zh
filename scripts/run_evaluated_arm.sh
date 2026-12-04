#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
arm=${1:?Expected base, spark_grpo_zero or spark_tutorrl}
case "$arm" in base|spark_grpo_zero|spark_tutorrl) ;; *) exit 2;; esac
: "${CUDA_VISIBLE_DEVICES:?Set the GPU IDs allocated to this job}"
: "${TUTORRL_ROLLOUT_PYTHON:?Set the Spark vLLM environment Python}"
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
if [[ ${SPARK_FORMAL_RESUME:-} == 1 ]]; then
    python3 scripts/formal_recovery.py bind "$(dirname "$(pwd -P)")" "$(pwd -P)"
fi
assets=${TEACHER_BENCH_ASSETS:-$root/teacher-benchmarks}
out=${EVAL_OUT:-$root/formal-cab-bilingual-v2/tutor-evaluation}
screen=${SCREEN_OUT:-$root/mixed-screen/full}
external=${EVAL_EXTERNAL:-../datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl}
python=${TRAIN_PYTHON:-python}
export MODEL_ROOT=${MODEL_ROOT:-$root/models}
export SPARK_STUDENT="$MODEL_ROOT/Qwen3.5-2B" SPARK_TEACHER="$MODEL_ROOT/Spark-X2.6-4B"
export SPARK_TRAIN_JUDGE=${SPARK_TRAIN_JUDGE:-$MODEL_ROOT/Qwen3.8-27B-FP8}
if [[ "$arm" == spark_grpo_zero ]]; then
    expected="$(pwd -P)/checkpoints/spark_tutorrl"
    [[ "${SPARK_OFFLINE_C_ARCHIVE:-}" == "$expected" && -s "$expected/curve/000300.json" ]] || {
        echo "B requires this run's completed C classroom archive: $expected" >&2; exit 2;
    }
elif [[ -n "${SPARK_OFFLINE_C_ARCHIVE:-}" ]]; then
    echo 'Only B can replay archived C classrooms' >&2; exit 2
fi
mkdir -p "$out/work"
# The checkpoints and classroom training port are shared across runs in this checkout.
exec 9>checkpoints-eval.lock
flock -n 9 || { echo 'Another train/eval chain owns this checkout' >&2; exit 1; }
# Check both real inputs before spending the training budget.
"$python" -c 'from pathlib import Path; import sys; from tutor_eval.data import split,external; split(Path(sys.argv[1])); external(Path(sys.argv[2]))' "$screen" "$external"
if [[ "$arm" != base ]]; then
    train_file="$screen/train_10000.jsonl"
    checkpoint="checkpoints/$arm/model"
    marker="checkpoints/$arm/evaluated-training.json"
    train_hash=$(sha256sum "$train_file" | cut -d' ' -f1)
    if [[ -f "$marker" ]]; then
        "$python" -c 'import json,sys; from pathlib import Path; from tutor_eval.service import checkpoint_id; sys.exit(0 if json.loads(Path(sys.argv[1]).read_text()) == {"train":sys.argv[2],"checkpoint":checkpoint_id(Path(sys.argv[3]))} else "Checkpoint or training split changed")'  "$marker" "$train_hash" "$checkpoint"
    else
        # A pre-existing unmanaged training run may have been fit on another split.
        if [[ -d "checkpoints/$arm" && ! -e "checkpoints/$arm/evaluated-train.sha256" ]]; then
            echo "Existing training directory has no split provenance. Use tutor_eval collect for an independently verified checkpoint." >&2
            exit 1
        fi
        mkdir -p "checkpoints/$arm"
        if [[ -f "checkpoints/$arm/evaluated-train.sha256" && "$(cat "checkpoints/$arm/evaluated-train.sha256")" != "$train_hash" ]]; then
            echo 'Cannot resume GRPO on a different split' >&2; exit 1
        fi
        echo "$train_hash" > "checkpoints/$arm/evaluated-train.sha256"
        IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
        if [[ ${#devices[@]} -ne 4 ]]; then echo 'GRPO is configured for four allocated GPUs' >&2; exit 1; fi
        "$python" run_spark_tutorrl.py "$arm" --screen-dir "$screen"
        "$python" -c 'import sys; from pathlib import Path; from tutor_eval.io import save; from tutor_eval.service import checkpoint_id; save(Path(sys.argv[1]), {"train":sys.argv[2],"checkpoint":checkpoint_id(Path(sys.argv[3]))})' "$marker" "$train_hash" "$checkpoint"
    fi
fi
"$python" -m tutor_eval prepare-benchmarks --assets "$assets"
"$python" -m tutor_eval collect "$arm" --screen-dir "$screen" --external "$external" --out "$out" --teacher-benchmarks "$assets"
# Collection has released all teacher/student workers. Both scorers read sealed exports.
IFS=, read -ra score_devices <<< "$CUDA_VISIBLE_DEVICES"
CUDA_VISIBLE_DEVICES="${score_devices[1]}" "$python" -m tutor_eval score-mathtutorbench \
    "$out/export/$arm/mathtutorbench.jsonl.gz" --assets "$assets" --out "$out" &
ped_pid=$!
trap 'kill "$ped_pid" 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES="${score_devices[0]}" "$python" -m tutor_eval grade glm \
    "$out/export/$arm/socraticmath.jsonl.gz" "$out/export/$arm/mrbench.jsonl.gz" --out "$out"
wait "$ped_pid"
trap - EXIT

if [[ "$arm" == spark_grpo_zero ]]; then
    "$python" - "$out/export/$arm/training-method.json" <<'PYMETA'
import os
import sys
from pathlib import Path
from tutor_eval.io import save
from tutor_eval.service import checkpoint_id

archive = Path(os.environ["SPARK_OFFLINE_C_ARCHIVE"])
save(Path(sys.argv[1]), dict(arm="B", method="offline grouped policy updates on fixed C trajectories",
     teacher_initialization="original Spark-X2.6-4B", archive=str(archive),
     teacher_checkpoint=checkpoint_id(Path("checkpoints/spark_grpo_zero/model")),
     train_sha256=(archive / "evaluated-train.sha256").read_text().strip(),
     student_answer_samples_per_conversation=8, judge_penalty=0, online_training_rollouts=False,
     evaluation="fresh rollouts from trained B"))
PYMETA
fi
