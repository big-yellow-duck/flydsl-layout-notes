#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$1
extra=()
case $base in
    dual) seed=721683;;
    qsa) seed=992331;extra+=(--qsa);;
    *) exit 2;;
esac
campaign() {
    local tag=${base}_$1
    local plan=${base}_$2
    shift 2
    ./run.sh "$tag" dual.py --tail "$PWD/runs/$tag.jsonl" --plan "$PWD/runs/$plan.json" --routes "$PWD/runs/dual_prior.json" --seed "$seed" "${extra[@]}" "$@"
}
case $2 in
    screen)
        campaign tail_probe tail_sample --rounds 6
        ((seed+=88931))
        campaign tail_scan tail_grid --rounds 6 ;;
    compare)
        test -s "runs/${base}_initial.json"
        cp "runs/${base}_final.json" "runs/${base}_pre_tail.json"
        python pair_tail.py challenge "$base"
        ((seed+=311282))
        campaign tail_rerun tail_short --rounds 12 --reverse
        python pair_tail.py merge "$base";;
    *) exit 2;;
esac
