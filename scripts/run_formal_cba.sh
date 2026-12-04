#!/usr/bin/env bash
# Run the bilingual C/A/offline-B queue on the fixed physical allocation 0,1,2,3.
set -euo pipefail
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
code=$(cd "$(dirname "$0")/.." && pwd -P)
run=$(dirname "$code")
run_name=$(basename "$run")
[[ "$code" == "$root/$run_name/code" && "$run_name" =~ ^formal-cab-bilingual-v2(-[a-zA-Z0-9-]+)?$ ]] || {
  echo "Install this checkout in a dedicated $root/formal-cab-bilingual-v2[-name]/code directory" >&2; exit 2;
}
export EVAL_OUT="$run/tutor-evaluation"
mkdir -p "$run/logs"
service_prefix=${run_name/formal-cab/spark-cab}
unit=$service_prefix-four
case ${1:-} in
  launch)
    [[ $# -eq 1 ]] || { echo 'The fixed four-GPU queue takes no deadline.' >&2; exit 2; }
    loginctl enable-linger "$(id -un)"
    [[ $(loginctl show-user "$(id -un)" -p Linger --value) == yes ]]
    for original in spark-cba-four spark-offline-b-after-ca; do
      if systemctl --user is-active --quiet "$original.service"; then
        echo "Original CAB still owns or is waiting for GPUs: $original" >&2; exit 1
      fi
    done
    if [[ "$unit" != spark-cab-bilingual-v2-four ]] && systemctl --user is-active --quiet spark-cab-bilingual-v2-four.service; then
      echo "The earlier bilingual queue is still running" >&2; exit 1
    fi
    python3 "$code/scripts/formal_recovery.py" bind "$run" "$code"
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
    env_args=(--setenv="SCREEN_ROOT=$root")
    for key in SPARK_STUDENT_REPLICAS SPARK_TRAIN_JUDGE_PYTHON SPARK_TRAIN_JUDGE SPARK_NATIVE_HOST_MIRROR; do
      if [[ -n ${!key:-} ]]; then env_args+=(--setenv="$key=${!key}"); fi
    done
    systemd-run --user --no-ask-password --collect --unit="$unit" "${env_args[@]}" \
      --property=KillMode=control-group --property=TimeoutStopSec=15s \
      "$code/scripts/run_formal_cba.sh" four ;;
  retry-record)
    exec python3 "$code/scripts/formal_recovery.py" record "$run" "$code" ;;
  curves)
    # This host stores its existing SwanLab login under the luobo Conda prefix.
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate luobo
    arm=${2:-spark_tutorrl}
    unit="$service_prefix-curve-$arm"
    if ! systemctl --user is-active --quiet "$unit.service"; then
      systemd-run --user --unit="$unit" --collect --setenv="SWANLAB_ROOT=${SWANLAB_ROOT:-$HOME}" --property=Restart=on-failure --property=RestartSec=60s \
        "$HOME/miniconda3/envs/luobo/bin/python" -u "$code/scripts/swanlab_curve.py" "$arm"
    fi ;;
  four)
    phase=four
    exec >>"$run/logs/$phase.log" 2>&1
    exec 8>"$run/cba.lock"
    flock -n 8 || { echo "The formal queue is already owned by another process"; exit 1; }
    # All audited sibling directories share the same four physical devices.
    exec 6>"$root/formal-cab-bilingual-v2.gpu.lock"
    flock -n 6 || { echo "Another bilingual queue is using the four GPUs"; exit 75; }
    if [[ "$run_name" != formal-cab-bilingual-v2 && -f "$root/formal-cab-bilingual-v2/cba.lock" ]]; then
      exec 5<"$root/formal-cab-bilingual-v2/cba.lock"
      flock -n 5 || { echo "The earlier bilingual queue is using the GPUs"; exit 75; }
    fi
    python3 "$code/scripts/formal_recovery.py" bind "$run" "$code" || exit 75
    # The original formal service and its offline B already respect this lock.
    if [[ -f "$root/formal-cba/cba.lock" ]]; then
      exec 7<"$root/formal-cba/cba.lock"
      flock -n 7 || { echo "Original queue is using the GPUs"; exit 75; }
    fi
    # systemd 245 retries a rejected ExecCondition. Exit 75 is a recorded failure
    # that does not allocate GPUs or schedule another restart.
    if ! python3 "$code/scripts/formal_recovery.py" allow "$run" "$code"; then
      echo "$(date -Is) Automatic recovery stopped; see $run/logs/recovery.jsonl"
      exit 75
    fi
    cd "$code"
    export SCREEN_ROOT="$root" TRAIN_PYTHON="$root/formal-cba/trainenv/bin/python"
    export PATH="$root/formal-cba/trainenv/bin:$HOME/miniconda3/envs/luobo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
    export EVAL_EXTERNAL="$root/datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
    export SPARK_TRAIN_JUDGE_PYTHON=${SPARK_TRAIN_JUDGE_PYTHON:-$run/judge-env/bin/python}
    export SPARK_CLASSROOM_GPUS=0,1,2,3
    # Two independent streams of teacher trajectories, each fitting across two cards.
    export SPARK_NATIVE_REPLICAS=2 SPARK_CLASSROOM_SHARDS=2 SPARK_NATIVE_BATCH=8
    export SPARK_STUDENT_REPLICAS=${SPARK_STUDENT_REPLICAS:-2}
    export SPARK_REF_CPU_OFFLOAD=1 SPARK_TRAIN_MEMORY_LEVEL=2
    export SPARK_NATIVE_TEACHER_PYTHON="$TRAIN_PYTHON"
    export TUTORRL_ROLLOUT_PYTHON="$root/mixed-screen/venv/bin/python"
    export SPARK_FORMAL_RESUME=1 DS_SKIP_CUDA_CHECK=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=2 HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
    export WANDB_MODE=disabled HF_HOME="$run/hf"
    unset TUTOR_EVAL_API_KEY OPENAI_API_KEY
    monitor_devices=$CUDA_VISIBLE_DEVICES
    /usr/bin/stdbuf -oL /usr/bin/nvidia-smi -i "$monitor_devices" \
      --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader,nounits -l 5 8>&- >>"$run/logs/gpu-$phase-5s.csv" &
    monitor_pid=$!
    trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
    unset SPARK_OFFLINE_C_ARCHIVE
    for arm in spark_tutorrl base spark_grpo_zero; do
      marker=$arm
      if [[ "$arm" == spark_grpo_zero ]]; then marker=offline-b; fi
      [[ ! -e "$run/$marker.finished" ]] || continue
      echo "$(date -Is) $phase START $arm training=$CUDA_VISIBLE_DEVICES classroom=$SPARK_CLASSROOM_GPUS"
      if [[ "$arm" == spark_grpo_zero ]]; then
        export SPARK_OFFLINE_C_ARCHIVE="$code/checkpoints/spark_tutorrl"
        [[ -s "$SPARK_OFFLINE_C_ARCHIVE/curve/000300.json" ]]
        cmp "$SPARK_OFFLINE_C_ARCHIVE/evaluated-train.sha256" <(sha256sum "$root/mixed-screen/full/train_10000.jsonl" | cut -d' ' -f1)
        "$code/scripts/run_formal_cba.sh" curves "$arm"
      fi
      bash scripts/run_evaluated_arm.sh "$arm"
      touch "$run/$marker.finished"
      echo "$(date -Is) FINISHED $arm"
    done ;;
  *) echo 'Usage: run_formal_cba.sh launch' >&2; exit 2;;
esac
