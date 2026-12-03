#!/usr/bin/env bash
# Install server-owned jobs. DEADLINE must be an absolute time in Asia/Shanghai.
set -euo pipefail
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
run="$root/formal-cba"
code=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$run/logs"
case ${1:-} in
  launch)
    deadline=$(TZ=Asia/Shanghai date -d "${2:?Supply YYYY-MM-DD HH:MM:SS}" +%s)
    key=$(date -u -d "@$deadline" +%Y%m%d%H%M)
    night="spark-cba-$key-night"
    day="spark-cba-$key-day"
    common=(--user --no-ask-password --property=KillMode=control-group --property=TimeoutStopSec=15s)
    loginctl enable-linger "$(id -un)"
    [[ $(loginctl show-user "$(id -un)" -p Linger --value) == yes ]]
    "$code/scripts/run_formal_cba.sh" curves
    for service in "$night.service" "$day.service"; do
      if systemctl --user is-active --quiet "$service"; then echo "$service already running"; exit 0; fi
    done
    remaining=$((deadline - $(date +%s) - 180))
    if (( remaining > 0 )); then
      # The absolute timer protects against clock adjustments. RuntimeMaxSec is independent.
      stop_at=$(date -u -d "@$((deadline - 180))" '+%F %T UTC')
      day_at=$(date -u -d "@$deadline" '+%F %T UTC')
      if ! systemctl --user is-active --quiet "$night-stop.timer"; then
        systemd-run --user --unit="$night-stop" --on-calendar="$stop_at" --timer-property=AccuracySec=1s /usr/bin/systemctl --user stop "$night.service"
      fi
      if ! systemctl --user is-active --quiet "$day.timer"; then
        systemd-run "${common[@]}" --unit="$day" --on-calendar="$day_at" --timer-property=AccuracySec=1s "$code/scripts/run_formal_cba.sh" day "$deadline"
      fi
      remaining=$((deadline - $(date +%s) - 180))
      ((remaining > 0)) || exit 0
      systemd-run "${common[@]}" --unit="$night" --collect --property="RuntimeMaxSec=${remaining}s" "$code/scripts/run_formal_cba.sh" night "$deadline"
    else
      systemd-run "${common[@]}" --unit="$day-now" --collect "$code/scripts/run_formal_cba.sh" day "$deadline"
    fi ;;
  curves)
    # This host stores its existing SwanLab login under the luobo Conda prefix.
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate luobo
    for arm in spark_tutorrl spark_grpo_zero; do
      unit=spark-cba-curve-$arm
      if ! systemctl --user is-active --quiet "$unit.service"; then
        systemd-run --user --unit="$unit" --collect --setenv="SWANLAB_ROOT=${SWANLAB_ROOT:-$HOME}" --property=Restart=on-failure --property=RestartSec=60s \
          "$HOME/miniconda3/envs/luobo/bin/python" -u "$code/scripts/swanlab_curve.py" "$arm"
      fi
    done ;;
  night|day)
    phase=$1
    deadline=${2:?}
    exec >>"$run/logs/$phase.log" 2>&1
    exec 8>"$run/cba.lock"
    if [[ $phase == day ]]; then flock -w 120 8; else flock -n 8; fi
    cd "$code"
    export SCREEN_ROOT="$root" TRAIN_PYTHON="$run/trainenv/bin/python"
    export PATH="$run/trainenv/bin:$HOME/miniconda3/envs/luobo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
    export EVAL_EXTERNAL="$root/datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
    export SPARK_CLASSROOM_GPUS=0,1,2,3
    if [[ $phase == night ]]; then
      (( $(date +%s) < deadline - 180 )) || exit 0
      export SPARK_CLASSROOM_GPUS=4,5,6,7
    else
      export SPARK_CLASSROOM_SHARDS=4
    fi
    export SPARK_NATIVE_TEACHER_PYTHON="$TRAIN_PYTHON"
    export TUTORRL_ROLLOUT_PYTHON="$root/mixed-screen/venv/bin/python"
    export SPARK_FORMAL_RESUME=1 DS_SKIP_CUDA_CHECK=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=2 HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
    export WANDB_MODE=disabled HF_HOME="$root/formal-cba/hf"
    unset TUTOR_EVAL_API_KEY OPENAI_API_KEY
    monitor_devices=$CUDA_VISIBLE_DEVICES
    [[ $phase != night ]] || monitor_devices+=,4,5,6,7
    /usr/bin/stdbuf -oL /usr/bin/nvidia-smi -i "$monitor_devices" \
      --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader,nounits -l 5 8>&- >>"$run/logs/gpu-$phase-5s.csv" &
    monitor_pid=$!
    trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
    for arm in spark_tutorrl spark_grpo_zero base; do
      [[ ! -e "$run/$arm.finished" ]] || continue
      echo "$(date -Is) $phase START $arm training=$CUDA_VISIBLE_DEVICES classroom=$SPARK_CLASSROOM_GPUS"
      bash scripts/run_evaluated_arm.sh "$arm"
      touch "$run/$arm.finished"
      echo "$(date -Is) FINISHED $arm"
    done ;;
  *) echo 'Usage: run_formal_cba.sh launch "YYYY-MM-DD 08:00:00"' >&2; exit 2;;
esac
