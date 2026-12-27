#!/bin/bash
# Execute from an unpacked copy. full regenerates tables inside that copy.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p tmp results examples media
for x in ringstat approx; do
    dest=$x
    if [ "$x" = "ringstat" ]; then dest=ring; fi
    if [ "$(uname)" = Darwin ]; then
        cc -O3 -dynamiclib "$x.c" -o "$dest.so"
    else
        cc -O3 -fPIC -shared "$x.c" -o "$dest.so" -lm
    fi
done
case "${1:-check}" in
    check) python3 check_run.py ;;
    stats) python3 stats.py ;;
    full)
        for src in recipes.py sector_dev.py study.py confirm.py sensitivity.py stats.py check_run.py; do python3 "$src"; done ;;
    examples)
        python3 choose_demo.py side code
        python3 replay_views.py
        python3 extra_demo.py
        python3 movie_data.py
        python3 layout_frames.py ;;
    films)
        export FF="${FF:-ffmpeg}"
        export SPRAY_OUT="${SPRAY_OUT:-$PWD/output/}"
        mkdir -p "$SPRAY_OUT"
        bash film/batch.sh all
        python3 movie_data.py
        python3 layout_frames.py
        for i in 0 1 2 3; do node movies.cjs "$i" sample; node movies.cjs "$i"; done
        python3 report.py ;;
    *) echo "Expected check, stats, full, examples, or films" >&2; exit 2 ;;
esac
