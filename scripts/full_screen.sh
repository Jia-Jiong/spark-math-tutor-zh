#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
action=${1:-run}
if (($#)); then shift; fi
root=${SCREEN_ROOT:-/data/gaosunxiang/luobo_spark}
out=${SCREEN_OUT:-$root/mixed-screen/full}
case "$action" in
    status) exec "${SCREEN_PYTHON:-python3}" -m fullscreen.run status --out "$out" "$@" ;;
    run) : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the allocated physical GPU IDs}" ;;
    prepare) ;;
    *) echo 'Expected prepare, run or status' >&2; exit 2 ;;
esac
mkdir -p "$root/mixed-screen"
envdir="$root/mixed-screen/venv"
(
    flock 9
    if [[ ! -x "$envdir/bin/python" ]]; then
        "${SCREEN_PYTHON:-python3.12}" -m venv "$envdir"
    fi
    req=$(sha256sum fullscreen/requirements.txt | cut -d' ' -f1)
    if [[ ! -f "$envdir/screen-requirements" || "$(cat "$envdir/screen-requirements")" != "$req" ]]; then
        "$envdir/bin/python" -m pip install -r fullscreen/requirements.txt
        echo "$req" > "$envdir/screen-requirements"
    fi
) 9>"$root/mixed-screen/setup.lock"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec "$envdir/bin/python" -u -m fullscreen.run "$action" --data "$root/mixed-screen/data" \
    --models "${SCREEN_MODELS:-$root/models}" --out "$out" "$@"
