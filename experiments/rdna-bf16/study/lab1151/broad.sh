#!/usr/bin/env bash
# Re-run two independent confirmations from the wider frozen screening pass.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f runs/graphs_only ]]; then ./device_priority.sh wide; fi
test -s runs/coverage.log && grep -q 'measured 3800 missing 0' runs/coverage.log
test -s runs/r_checked/results.csv
./late.sh >runs/late.log 2>&1
python broad.py graph
for row in "bvi vllm 24 512113" "bfi torch 24 610163" "bmi mm 24 630113" "bvs vllm 24 348981" "bvl vllm 24 234879" "bvh vllm 18 437182"; do
    read -r tag caller rounds seed <<<"$row"
    if ! python -c 'import json,sys;sys.exit(sys.argv[1] not in json.load(open("runs/broad_plans.json")))' "$tag"; then continue; fi
    ./pair.sh "$tag" "$tag" graph "$caller" "$rounds" "$seed" --full --min-rounds 12
done
if [[ -f runs/graphs_only ]]; then
    python broad.py join
else
python broad.py eager
for row in "beh vllm 541241" "bef torch 351108" "bem mm 522511" "bev vllm 171547"; do
    read -r tag caller seed <<<"$row"
    if ! python -c 'import json,sys;sys.exit(not any(g["plan"]==sys.argv[1] for g in json.load(open("final.json"))["groups"]))' "$tag"; then continue; fi
    if [[ $tag == beh ]]; then
        ./pair.sh "$tag" "$tag" heads vllm 24 "$seed"
    else
        ./pair.sh "$tag" "$tag" eager "$caller" 24 "$seed" --min-m 1
    fi
done
fi
python capture_extra.py append
python review.py final.json --dest runs/broad_review
