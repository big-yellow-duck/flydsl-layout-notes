#!/usr/bin/env bash
# Nested discovery only. The winner must be frozen before dual_confirm.sh.
set -euo pipefail
cd "$(dirname "$0")"
base=$1
extra=()
case "$base" in
    dual) seed=621854;;
    qsa) seed=647083;extra+=(--qsa);;
    *) exit 2;;
esac
for stage in wide_probe wide playoff; do
    flags=()
    case $stage in
        wide_probe) plan=wide_pilot; rounds=6;;
        wide) plan=wide_plan; rounds=6;;
        playoff) plan=playoff; rounds=12; flags+=(--reverse)
                 python pair_wide.py compare "$base";;
    esac
    name=${base}_$stage
    ./run.sh "$name" dual.py "$PWD/runs/$name.jsonl" --plan "$PWD/runs/${base}_$plan.json" --routes "$PWD/runs/dual_prior.json" --seed "$seed" --rounds "$rounds" "${flags[@]}" "${extra[@]}"
    ((seed+=54348))
done
python pair_wide.py merge "$base"
