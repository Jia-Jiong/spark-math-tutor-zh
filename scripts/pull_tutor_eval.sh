#!/usr/bin/env bash
# Run on the Mac. A pull never deletes or overwrites local DeepSeek reports.
set -euo pipefail
host=${1:?Expected the SSH host alias for the GPU server}
local_dir=${2:?Expected the local evaluation directory}
remote_dir=${3:-/data/gaosunxiang/luobo_spark/formal-cab-bilingual-v2/tutor-evaluation}
mkdir -p "$local_dir/export"
rsync -rt --partial-dir=.rsync-partial --include='*/' --include='main.jsonl.gz' --include='training-method.json' --include='socraticmath.jsonl.gz' --include='math.json' \
  --include='teacher-benchmarks.plan.json' --include='mrbench.jsonl.gz' --include='mrbench.glm.*' --include='mathtutorbench.*' \
  --include='glm.verdicts.jsonl.gz' --include='glm.report.json' --exclude='*' \
  "$host:${remote_dir%/}/export/" "$local_dir/export/"
# Import an MRBench API run performed on the server without replacing any Mac verdict.
rsync -rt --ignore-existing --partial-dir=.rsync-partial --include='*/' --include='mrbench.deepseek.*' --exclude='*' \
  "$host:${remote_dir%/}/export/" "$local_dir/export/"

# The B export is produced last. Show the follow-up once all three evaluations exist.
report_dir=$(cd "$(dirname "$0")/../docs" && pwd -P)
for arm in spark_tutorrl base spark_grpo_zero; do
  for report in glm.report.json mrbench.glm.report.json mathtutorbench.report.json; do
    [[ -s "$local_dir/export/$arm/$report" ]] || exit 0
  done
done
printf '\nCAB 三组评测已收齐。请阅读教师奖励改进 README：\n%s\n' "$report_dir/README-reward-replay.md"
