#!/usr/bin/env bash
# Launch one rank-local experiment from a copy of rdna-bf16-shapes.
# The caller assigns one visible GPU. lab1151/run.sh serializes all APU work.
set -euo pipefail
cd "$(dirname "$0")/.."
arch=${1:?gfx1151, gfx1100 or gfx1201}
stage=${2:?screen, nominate, joint, freeze, confirm or review}
tp=${3:?tensor parallel width}
i=${4:-0}
case "$arch" in gfx1151|gfx1100|gfx1201);; *) exit 1;;esac
[[ $tp == 1 || $tp == 2 ]]
[[ $i == 0 || $i == 1 ]]
family=wide
out=shared_wmma
name=${WIDE_NAME:-screen}
data=wide
if [[ ${ORDERED:-0} == 1 ]]; then
    family=ordered
    out=shared_ordered
    data=shared
    name=${WIDE_NAME:-ordered_grid}
fi
lab="$PWD/lab${arch#gfx}"
inputs="$PWD/lab1151/runs/wide/$arch"
folder="${WIDE_DIR:-$lab/runs/$out}/tp$tp"
trial="$folder/$name"
ctl="${WIDE_CONTROLS:-$lab/rdna_linear/routes.json}"
test -s "$ctl"
mkdir -p "$trial"
run_gpu(){
    local tag="$1" mode="$2" plan="$3" dest="$4" layers="$5" rounds="$6" seed="$7" silu="$8"
    local args=(-m "shared_mlp.${family}_bench" "$dest" --tp "$tp" --plan "$plan" --routes "$ctl" --phase "$mode" --mode "$silu" --layers "$layers" --rounds "$rounds" --seed "$seed")
    test -s "$plan"
    if [[ $i == 1 ]];then
        args+=(--reverse --rank "$((tp-1))")
        if [[ -n "${WIDE_WEIGHTS:-}" ]];then
            args+=(--weights "$WIDE_WEIGHTS")
            if [[ $tp == 1 && "$arch" == gfx1151 ]];then
                args+=(--inputs "${WIDE_ACTIVATIONS:-$PWD/lab1151/runs/$data/inputs}")
            fi
        fi
    fi
    if [[ -e "$dest" ]];then
        python -B - "$plan" "$dest" "$ctl" "$seed" "$layers" "$silu" "$family" <<'PY'
import sys,json
from pathlib import Path
from shared_mlp.wide_search import HERE,signature
if sys.argv[7]=="ordered":from shared_mlp.ordered_bench import signature
p,d,c=map(Path,sys.argv[1:4])
sha=signature(HERE,p,c)
got={}
for r in map(json.loads,d.read_text().splitlines()):
    assert r["seed"]==int(sys.argv[4]) and r["layers"]==int(sys.argv[5]) and r["activation"]==sys.argv[6] and r["source_sha"]==sha
    got.setdefault(r["key"],[]).extend(r["specs"])
assert got==json.loads(p.read_bytes())
PY
        return
    fi
    if [[ "$arch" == gfx1151 ]];then
        if [[ "$stage" == confirm && -f "$lab/runs/graphs_only" ]]; then
            args=(-m lab1151.event_trial "${args[@]:1}")
        fi
        "$lab/run.sh" "${family}_$tag" "${args[@]}"
    else
        python -u -B "${args[@]}"
    fi
}
case "$stage" in
screen)
    run_gpu "smw_${name}${tp}_$i" screen "$inputs/$name$tp.json" "$trial/screen$i.jsonl" 12 6 "$((441611+129310*i+tp))" compiled
    ;;
nominate)
    python -B -m "shared_mlp.${family}_search" nominate "$trial/joint.json" --tp "$tp" --plan "$inputs/$name$tp.json" --runs "$trial"/screen{0,1}.jsonl
    ;;
joint)
    run_gpu "smw_${name}${tp}_joint$i" joint "$trial/joint.json" "$trial/rotate$i.jsonl" 40 12 "$((547391-260300*i+tp))" compiled
    run_gpu "smw_${name}${tp}_hot$i" joint "$trial/joint.json" "$trial/single$i.jsonl" 1 12 "$((891729-186168*i+tp))" compiled
    ;;
freeze)
    python -B -m "shared_mlp.${family}_search" freeze "$trial/hold.json" --tp "$tp" --plan "$trial/joint.json" --runs "$trial"/rotate{0,1}.jsonl --single "$trial"/single{0,1}.jsonl
    ;;
confirm)
    cmp "$ctl" "$folder/../controls.json"
    for silu in compiled hip;do
        offset=0
        if [[ $silu == hip ]];then offset=48612;fi
        run_gpu "smw_${silu}${tp}_rotate$i" confirm "$folder/hold.json" "$folder/$silu/rotate$i.jsonl" 40 24 "$((215079+150102*i+offset+tp))" "$silu"
        run_gpu "smw_${silu}${tp}_hot$i" confirm "$folder/hold.json" "$folder/$silu/single$i.jsonl" 1 24 "$((675225+131108*i+offset+tp))" "$silu"
    done
    ;;
review)
    python -B -m "shared_mlp.${family}_search" confirm "$folder/routes.json" --folder "$folder" --tp "$tp" --routes "$ctl"
    ;;
*) echo "Unexpected stage $stage" >&2; exit 1;;
esac
