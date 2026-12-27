#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
py=$(command -v "${PYTHON:-python3}")
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/AC/bead:$root/AC/engineering${PYTHONPATH:+:$PYTHONPATH}"
cd "$root/AC/ba_priority"
case "${1:-check}" in
  check) "$py" -B verify.py ;;
  full)
    "$py" -B verify.py
    work=$(mktemp -d "$root/rerun.XXXXXXXX")
    mkdir -p "$work/AC"
    cp -R "$root/AC/ba_priority" "$root/AC/bead" "$root/AC/engineering" "$work/AC/"
    export PYTHONPATH="$work/AC/bead:$work/AC/engineering:$PYTHONPATH"
    cd "$work/AC/ba_priority"
    echo "Rerun directory: $work"
    "$py" -B trial.py
    "$py" -B sweep.py
    "$py" -B budget.py
    "$py" -B verify.py --recomputed
    ;;
  *) echo 'Usage: bash run.sh [check|full]' >&2; exit 2 ;;
esac
