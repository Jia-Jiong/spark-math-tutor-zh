#!/usr/bin/env bash
# Run on the Mac. A pull never deletes or overwrites local DeepSeek reports.
set -euo pipefail
host=${1:?Expected the SSH host alias for the GPU server}
local_dir=${2:?Expected the local evaluation directory}
remote_dir=${3:-/data/gaosunxiang/luobo_spark/tutor-evaluation}
mkdir -p "$local_dir/export"
rsync -rt --partial-dir=.rsync-partial --include='*/' --include='main.jsonl.gz' --include='socraticmath.jsonl.gz' --include='math.json' \
  --include='teacher-benchmarks.plan.json' --include='mrbench.jsonl.gz' --include='mrbench.glm.*' --include='mathtutorbench.*' \
  --include='glm.verdicts.jsonl.gz' --include='glm.report.json' --exclude='*' \
  "$host:${remote_dir%/}/export/" "$local_dir/export/"
# Import an MRBench API run performed on the server without replacing any Mac verdict.
rsync -rt --ignore-existing --partial-dir=.rsync-partial --include='*/' --include='mrbench.deepseek.*' --exclude='*' \
  "$host:${remote_dir%/}/export/" "$local_dir/export/"
