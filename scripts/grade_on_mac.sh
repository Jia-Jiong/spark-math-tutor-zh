#!/usr/bin/env bash
# Pull published server records as they arrive. Restarting reuses completed verdicts.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:-${EVAL_SSH_HOST:-}}
if [[ -z "$host" && -f .eval-ssh-host ]]; then IFS= read -r host < .eval-ssh-host; fi
: "${host:?Pass the GPU host alias or set EVAL_SSH_HOST}"
out=${2:-"$PWD/../datasets/spark-cab-bilingual-v2-evaluation"}
remote=${3:-/data/gaosunxiang/luobo_spark/formal-cab-bilingual-v2/tutor-evaluation}
tutor_key=${TUTOR_EVAL_API_KEY:-}
unset TUTOR_EVAL_API_KEY
if [[ -z "$tutor_key" ]]; then
    printf '中科大平台 API Key（输入不回显） ' > /dev/tty
    IFS= read -rs tutor_key < /dev/tty
    printf '\n' > /dev/tty
    : "${tutor_key:?API Key 为空}"
fi
python=${EVAL_PYTHON:-python3}
arms=(spark_tutorrl base spark_grpo_zero)
finished=" "
while true; do
    if ! scripts/pull_tutor_eval.sh "$host" "$out" "$remote"; then
        echo 'Server export unavailable; scoring available local bundles and retrying later' >&2
    fi
    ready=0
    for arm in "${arms[@]}"; do
        folder="$out/export/$arm"
        if [[ -f "$folder/mrbench.jsonl.gz" && "$finished" != *" $arm-mr "* ]]; then
            if [[ ! -f "$folder/mrbench.deepseek.report.json" || ! -f "$folder/mrbench.deepseek.verdicts.jsonl.gz" ]]; then
                TUTOR_EVAL_API_KEY="$tutor_key" "$python" -m tutor_eval grade deepseek "$folder/mrbench.jsonl.gz" --out "$out"
            fi
            finished+="$arm-mr "
        fi
        if [[ -f "$folder/main.jsonl.gz" && ! -f "$folder/socraticmath.jsonl.gz" && "$finished" != *" $arm-main "* ]]; then
            TUTOR_EVAL_API_KEY="$tutor_key" "$python" -m tutor_eval grade deepseek "$folder/main.jsonl.gz" --out "$out"
            finished+="$arm-main "
        fi
        if [[ -f "$folder/main.jsonl.gz" && -f "$folder/socraticmath.jsonl.gz" ]]; then
            if [[ "$finished" != *" $arm "* ]]; then
                TUTOR_EVAL_API_KEY="$tutor_key" "$python" -m tutor_eval grade deepseek "$folder/socraticmath.jsonl.gz" --out "$out"
                finished+="$arm "
            fi
            if [[ -s "$folder/glm.report.json" && -s "$folder/glm.verdicts.jsonl.gz" &&
                  -s "$folder/mrbench.glm.report.json" && -s "$folder/mrbench.deepseek.report.json" &&
                  -s "$folder/mrbench.glm.verdicts.jsonl.gz" && -s "$folder/mrbench.deepseek.verdicts.jsonl.gz" &&
                  -s "$folder/mathtutorbench.report.json" && -s "$folder/mathtutorbench.jsonl.gz" &&
                  ( "$arm" != spark_grpo_zero || -s "$folder/training-method.json" ) ]]; then
                ready=$((ready+1))
            fi
        fi
    done
    if [[ $ready -eq ${#arms[@]} ]]; then
        exec "$python" -m tutor_eval report "$out/export"
    fi
    sleep 60
done
