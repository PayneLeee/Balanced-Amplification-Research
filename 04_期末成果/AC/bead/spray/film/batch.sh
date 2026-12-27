#!/bin/bash
# Enter the project Python environment before running. See README.md.
set -eu
cd "$(dirname "$0")"
replay_spray_trial() {
    sourcefile="../examples/$1.npz"
    output="final/$2"
    if [ "$2" = "wide" ] || [ "$2" = "newwide" ]; then
        python3 render.py --src "$sourcefile" --out "$output" --width 1920 --height 1080 --fps 30
        python3 check.py --src "$sourcefile" --out "$output" --size 1920 1080 --dose
    else
        python3 render.py --src "$sourcefile" --out "$output" --width 1152 --height 864 --fps 30 --close
        python3 check.py --src "$sourcefile" --out "$output" --size 1152 864 --dose
    fi
}
set_name=${1:-all}
case "$set_name" in
    all|new|previous) ;;
    *) echo "Expected all, new or previous" >&2; exit 2 ;;
esac
if [ "$set_name" != "previous" ]; then
    replay_spray_trial new_BA16 newwide
    replay_spray_trial new_BA16 newcode
    replay_spray_trial new_LP newlp
    replay_spray_trial new_Encoder newenc
fi
if [ "$set_name" != "new" ]; then
    replay_spray_trial code_equal_BA16 wide
    replay_spray_trial code_equal_BA16 code
    replay_spray_trial code_equal_LP lp
    replay_spray_trial side_fixed_BA16 side
    replay_spray_trial same_fixed_BA16 front
    replay_spray_trial side_fixed_BA4 linear
fi
