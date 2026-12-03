#!/usr/bin/env bash
# Run the complete C/B/A queue on the fixed physical allocation 0,1,2,3.
set -euo pipefail
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
run="$root/formal-cba"
code=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$run/logs"
unit=spark-cba-four
case ${1:-} in
  launch)
    [[ $# -eq 1 ]] || { echo 'The fixed four-GPU queue takes no deadline.' >&2; exit 2; }
    loginctl enable-linger "$(id -un)"
    [[ $(loginctl show-user "$(id -un)" -p Linger --value) == yes ]]
    "$code/scripts/run_formal_cba.sh" curves
    # A runtime drop-in also protects an existing transient invocation without stopping it.
    dropin="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/systemd/user/$unit.service.d"
    mkdir -p "$dropin"
    tmp=$(mktemp "$dropin/recovery.XXXXXX")
    cat >"$tmp" <<EOF
[Unit]
StartLimitIntervalSec=600
StartLimitBurst=4
[Service]
Restart=on-failure
RestartSec=45s
RestartPreventExitStatus=75
ExecStopPost="$code/scripts/run_formal_cba.sh" retry-record
EOF
    mv -f "$tmp" "$dropin/10-recovery.conf"
    systemctl --user daemon-reload
    case $(systemctl --user show "$unit.service" -p ActiveState --value) in
      active|activating|deactivating|reloading)
        echo "$unit.service already managed"
        exit 0 ;;
    esac
    python3 "$code/scripts/formal_recovery.py" reset "$run" "$code"
    systemd-run --user --no-ask-password --collect --unit="$unit" \
      --property=KillMode=control-group --property=TimeoutStopSec=15s \
      "$code/scripts/run_formal_cba.sh" four ;;
  retry-record)
    exec python3 "$code/scripts/formal_recovery.py" record "$run" "$code" ;;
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
  four)
    phase=four
    exec >>"$run/logs/$phase.log" 2>&1
    exec 8>"$run/cba.lock"
    flock -n 8 || { echo "The formal queue is already owned by another process"; exit 1; }
    # systemd 245 retries a rejected ExecCondition. Exit 75 is a recorded failure
    # that does not allocate GPUs or schedule another restart.
    if ! python3 "$code/scripts/formal_recovery.py" allow "$run" "$code"; then
      echo "$(date -Is) Automatic recovery stopped; see $run/logs/recovery.jsonl"
      exit 75
    fi
    cd "$code"
    export SCREEN_ROOT="$root" TRAIN_PYTHON="$run/trainenv/bin/python"
    export PATH="$run/trainenv/bin:$HOME/miniconda3/envs/luobo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
    export EVAL_EXTERNAL="$root/datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
    export SPARK_CLASSROOM_GPUS=0,1,2,3
    # Two independent streams of teacher trajectories, each fitting across two cards.
    export SPARK_NATIVE_REPLICAS=2 SPARK_CLASSROOM_SHARDS=2 SPARK_NATIVE_BATCH=8
    export SPARK_REF_CPU_OFFLOAD=1
    export SPARK_NATIVE_TEACHER_PYTHON="$TRAIN_PYTHON"
    export TUTORRL_ROLLOUT_PYTHON="$root/mixed-screen/venv/bin/python"
    export SPARK_FORMAL_RESUME=1 DS_SKIP_CUDA_CHECK=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=2 HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
    export WANDB_MODE=disabled HF_HOME="$root/formal-cba/hf"
    unset TUTOR_EVAL_API_KEY OPENAI_API_KEY
    monitor_devices=$CUDA_VISIBLE_DEVICES
    /usr/bin/stdbuf -oL /usr/bin/nvidia-smi -i "$monitor_devices" \
      --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader,nounits -l 5 8>&- >>"$run/logs/gpu-$phase-5s.csv" &
    monitor_pid=$!
    trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
    for arm in spark_tutorrl spark_grpo_zero base; do
      [[ ! -e "$run/$arm.finished" ]] || continue
      SPARK_OOM_RETRY_LEVEL=$(python3 "$code/scripts/formal_recovery.py" level "$run" "$code")
      export SPARK_OOM_RETRY_LEVEL
      echo "$(date -Is) $phase START $arm training=$CUDA_VISIBLE_DEVICES classroom=$SPARK_CLASSROOM_GPUS"
      bash scripts/run_evaluated_arm.sh "$arm"
      touch "$run/$arm.finished"
      echo "$(date -Is) FINISHED $arm"
    done ;;
  *) echo 'Usage: run_formal_cba.sh launch' >&2; exit 2;;
esac
