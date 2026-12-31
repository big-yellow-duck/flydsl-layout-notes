#!/usr/bin/env bash
# Example: batch.sh pass1 wide:4731983 slim:6492591
set -euo pipefail
cd "$(dirname "$0")/.."
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
routes="${ROUTES:-$PWD/runs/isa_base/routes.json}"
batch=$1
shift
for stage in confirm rotate; do
    for i in 0 1; do
        tag="dec31_pairs/$batch.$stage$i"
        ./run.sh "$tag" paired_study/batch.py "$stage" "$i" "$routes" "$@" || {
            tail -25 "runs/$tag.log"
            exit 1
        }
    done
    operation=rotate
    if [[ $stage == rotate ]]; then operation=publish; fi
    for job in "$@"; do
        python paired_study/review.py "$operation" "${job%:*}" --routes "$routes"
    done
done
