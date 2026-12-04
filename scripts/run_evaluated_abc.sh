#!/usr/bin/env bash
# The single formal queue owns the C/A/B order, GPU lock and the source of B's classrooms.
set -euo pipefail
exec "$(dirname "$0")/run_formal_cba.sh" launch
