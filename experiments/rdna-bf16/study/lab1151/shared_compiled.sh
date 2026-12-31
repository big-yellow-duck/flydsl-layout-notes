#!/usr/bin/env bash
# Independent replay of the exact selected shared-expert plans with Inductor SiLU.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD/runs/shared_mlp"
table="$PWD/${2:-rdna_linear}/shared_routes.json"
weights="${MODEL_PATH:-$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22}"
test -s "$table"
test -s "$root/controls.json"
case "${1:?use replay or profile}" in
replay)
    for tp in 1 2; do
        folder="$root/compiled/tp$tp"
        plan="$folder/hold.json"
        (cd ..; python -B -m shared_mlp.compiled "$plan" --arch gfx1151 --tp "$tp" --table "$table")
        python -c 'import sys,json; assert json.load(open(sys.argv[1]))' "$plan"
        for c in "rotate 40 207923 479967" "single 1 910931 594319";do
            read -r mode layers first second <<< "$c"
            for i in 0 1;do
                opts=(--seed "$first")
                if [[ $i == 1 ]];then
                    opts=(--seed "$second" --reverse --weights "$weights" --rank "$((tp-1))")
                fi
                target="$folder/$mode$i.jsonl"
                if [[ -s "$target" ]]; then
                    python - "$plan" "$target" "${opts[1]}" "$layers" <<'PY'
import sys, json
data=[json.loads(x) for x in open(sys.argv[2])]
assert all(r['seed']==int(sys.argv[3]) and r['layers']==int(sys.argv[4]) for r in data)
assert {r['key']:r['specs'] for r in data}==json.load(open(sys.argv[1]))
PY
                    continue
                fi
                ./run.sh "sm_compiled$tp-$mode$i" -m lab1151.event_trial shared_mlp.compiled "$target" --plan "$plan" \
                    --routes "$root/controls.json" --tp "$tp" --layers "$layers" "${opts[@]}"
            done
        done
    done
    ;;
profile)
    for mode in profile profile_compiled;do
        tag="sm_worker_$mode"
        args=()
        if [[ "$mode" == profile_compiled ]];then args+=(--native);fi
        COUNTERS="SQ_WAVES_sum SQ_INSTS_ALL_sum FETCH_SIZE" \
            ./run.sh "$tag" -m integration.shared_smoke --compile --profile --trial "$table" "${args[@]}"
        mkdir -p "$root/$mode"
        cp "runs/$tag.log" "runs/$tag"/gemm_{kernel_trace,marker_api_trace,counter_collection}.csv "$root/$mode/"
        (cd ..; python -B -m shared_mlp.counters "$root/$mode" gfx1151 --table "$table")
    done
    ;;
*) echo "Expected replay or profile" >&2; exit 1;;
esac
