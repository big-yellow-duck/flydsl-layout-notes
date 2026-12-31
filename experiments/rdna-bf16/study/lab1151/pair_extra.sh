#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$1
extra=()
case $base in
    dual) seed=48182;;
    qsa) seed=18192;extra+=(--qsa);;
    *) exit 2;;
esac
campaign() {
    local tag=${base}_$1
    local plan=${base}_$2
    shift 2
    ./run.sh "$tag" dual.py "$PWD/runs/$tag.jsonl" --plan "$PWD/runs/$plan.json" --routes "$PWD/runs/dual_prior.json" --seed "$seed" "${extra[@]}" "$@"
}
case $2 in
    screen)
        campaign extra_probe extra_sample --rounds 6
        ((seed+=88931))
        campaign extra extra_grid --rounds 6 ;;
    compare)
        test -s "runs/${base}_initial.json"
        cp "runs/${base}_final.json" "runs/${base}_after_wide.json"
        python pair_extra.py challenge "$base"
        ((seed+=311282))
        campaign extra_rerun extra_short --rounds 12 --reverse
        python pair_extra.py merge "$base";;
    *) exit 2;;
esac
