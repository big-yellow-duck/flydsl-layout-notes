#!/usr/bin/env bash
# Validate frozen HC replacements with the independent selector held fixed.
# Use a new label for any change to a plan, baseline or dispatch implementation.
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?pass the experiment name}
tables=$(realpath "${2:?pass the independent table folder}")
frozen=$(realpath "${3:-runs/hc/gfx1151}")
start=${4:-774193}
dest="$PWD/runs/hc/$tag"
mkdir -p "$dest"
model="$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22"
inputs="$PWD/runs/hc_inputs"
test -s "$model/model.safetensors.index.json" && test -s "$inputs/512.safetensors"
export PYTHONDONTWRITEBYTECODE=1
review() {
    (cd ..; python -B -m hc_gated.review "$@")
}
modes=(graph eager)
if [[ ${HC_EAGER_CACHE:-0} == 1 ]]; then
    # Match the same seeds as the eager half of the corresponding graph
    # plus eager run. All four graph sessions must have been performed.
    modes=(eager)
    ((start+=4*1551161))
fi
if [[ -f runs/graphs_only ]]; then modes=(graph); fi
for mode in "${modes[@]}"; do
    prefix=
    runner=bench
    module=(-m)
    if [[ $mode == graph && -f runs/graphs_only ]]; then module+=("lab1151.event_trial"); fi
    gate=(--aa)
    outflag=()
    if [[ $mode == eager ]]; then
        prefix=eager_
        runner=eager
        gate=()
        if [[ ${HC_EAGER_CACHE:-0} == 1 ]]; then gate+=(--cached); fi
        outflag=(--eager)
    fi
    control="${prefix}routes.json"
    file="$dest/$control"
    if [[ -f "$file" ]]; then cmp "$file" "$tables/$control"; else cp "$tables/$control" "$file"; fi
    src="$frozen/${mode}_live.json"
    plan="$dest/${mode}_plan.json"
    if [[ -f "$plan" ]]; then cmp "$plan" "$src"; else cp "$src" "$plan"; fi
    check="$dest/${mode}"
    rotation=()
    for phase in confirm rotate; do
        if [[ $phase == rotate ]]; then
            plan="${check}_rotplan.json"
            review rotate "$plan" --confirm "${check}"_confirm{0,1}.jsonl --check-plan "${check}_plan.json"
            if ! python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$plan"; then break; fi
            rotation=(--rotate "${check}"_rotate{0,1}.jsonl)
            gate+=(--rotate)
        fi
        for i in 0 1; do
            flags=()
            if [[ $phase == rotate || $i == 1 ]]; then flags+=(--weights "$model"); fi
            if [[ $i == 1 ]]; then flags+=(--reverse --inputs "$inputs"); fi
            ./run.sh "hc_${tag}_${mode}_${phase}$i" "${module[@]}" "hc_gated.$runner" "${check}_${phase}$i.jsonl" --plan "$plan" --routes "$file" --seed "$start" --rounds 24 "${gate[@]}" "${flags[@]}"
            ((start+=1551161))
        done
    done
    review publish "$dest/hc_$control" --routes "$file" --confirm "${check}"_confirm{0,1}.jsonl "${rotation[@]}" "${outflag[@]}" --csv "$check.csv"
    review publish "$dest/hc_$control" --routes "$file" --confirm "${check}"_confirm{0,1}.jsonl "${rotation[@]}" "${outflag[@]}" --csv "$check.csv" --verify
done
