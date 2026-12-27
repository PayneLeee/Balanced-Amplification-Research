#!/bin/bash
# In the extracted copy only.
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../../engineering:${PYTHONPATH:-}"
so=-shared
if [ "$(uname)" = Darwin ];then so=-dynamiclib;fi
cc -O3 -fPIC "$so" ringstat.c -o ring.so -lm
cc -O3 -fPIC "$so" approx.c -o approx.so -lm
cc -O3 -fPIC "$so" ../spin/ringstat.c -o ../spin/ring.so -lm
cc -O3 -std=c11 -ffp-contract=off -fPIC "$so" ../sat_glue/ring.c -o ../sat_glue/ring.so -lm
case "${1:-check}" in
    full)
        python3 mechanism/spin_fit/fit.py
        python3 mechanism/spin_fit/extended.py
        python3 -m mechanism.glue_fit
        python3 -m mechanism.glue_check
        python3 -m mechanism.probe ;;
    check)
        python3 -m mechanism.smoke ;;
    *) exit 1 ;;
esac
python3 -m mechanism.brief
