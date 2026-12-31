#!/usr/bin/env bash
# Confirm a single frozen plan twice using independent launches and fresh seeds.
set -euo pipefail
cd "$(dirname "$0")"
base=$1
plan=$2
mode=$3
caller=$4
rounds=$5
seed=$6
shift 6
for part in a b; do
    run=${base}_$part
    flags=()
    if [[ $part == b ]]; then
        flags+=(--reverse)
        ((seed+=154873))
    fi
    case "$mode" in
        graph)
            if [[ $caller == vllm ]]; then
                flags+=(--prior)
            fi
            ./run.sh "$run" evaluate.py "$run" "$plan" --caller "$caller" --duplicate --adaptive --rounds "$rounds" --seed "$seed" "${flags[@]}" "$@"
            ;;
        eager)
            ./run.sh "$run" eager_dense.py "$run" "runs/$plan.json" --caller "$caller" --adaptive --rounds "$rounds" --seed "$seed" "${flags[@]}" "$@"
            ;;
        heads)
            test "$caller" == vllm
            if [[ -f "runs/$run.jsonl" ]]; then
                python -c 'import json,sys; p,r=sys.argv[1:]; assert set(json.load(open(p)))=={json.loads(x)["key"] for x in open(r)}' "runs/$plan.json" "runs/$run.jsonl"
                continue
            fi
            sizes=$(python -c 'import json,sys;print(",".join(map(str,sorted({int(k.split("/")[1]) for k in json.load(open(sys.argv[1]))}))))' "runs/$plan.json")
            test -n "$sizes"
            ./run.sh "$run" -m integration.bench_heads "$PWD/runs/$run.jsonl" --plan "$PWD/runs/$plan.json" --ms "$sizes" --eviction read --rounds "$rounds" --seed "$seed" "${flags[@]}" "$@"
            ;;
        *) echo "Unknown benchmark mode" >&2; exit 1 ;;
    esac
done
