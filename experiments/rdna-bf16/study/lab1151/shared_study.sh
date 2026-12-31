#!/usr/bin/env bash
# Isolated local Qwen4 projection study. TP2 uses rank-local shards on one APU.
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:?use screen, joint or confirm}
tp=${2:?use 1 or 2}
control=${3:-rdna_linear}
label=${4:-shared_mlp}
dir="$PWD/runs/shared/gfx1151"
output="$PWD/runs/$label/tp$tp"
base="$dir/base.json"
suffix=""
if [[ "$tp" == 2 ]];then
    suffix=2
    base="$dir/base2.json"
else
    test "$tp" == 1
fi
weights="${MODEL_PATH:-$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22}"
routes="$PWD/$control/routes.json"
test -s "$routes"
bench() {
    local mode="$1" tag="$2" plan="$3" target="$4" layers="$5" rounds="$6" index="$7" seed="$8"
    local opts=()
    if [[ $index == 1 ]];then
        opts+=(--reverse --weights "$weights")
        if [[ "$tp" == 1 ]];then opts+=(--inputs "${WIDE_ACTIVATIONS:-$PWD/runs/shared/inputs}");else opts+=(--rank 1);fi
    fi
    test -s "$plan"
    if [[ -s "$target" ]];then
        python - "$target" "$plan" "$rounds" "$seed" <<'PY'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
table=json.load(open(sys.argv[2]))
got={}
for r in rows:
    assert r["rounds"]==int(sys.argv[3]) and r["seed"]==int(sys.argv[4])
    got.setdefault(r["key"],[]).extend(r["specs"])
assert got==table
PY
        return
    fi
    local module=(-m)
    if [[ "$stage" == confirm && -f runs/graphs_only ]]; then module+=("lab1151.event_trial"); fi
    ./run.sh "$tag" "${module[@]}" shared_mlp.bench "$target" --mode "$mode" --plan "$plan" --routes "$routes" --seed "$seed" --layers "$layers" --rounds "$rounds" --tp "$tp" --chunk 18 "${opts[@]}"
}
case "$stage" in
  screen)
    for i in 0 1;do
        tag=sm_scan$suffix$i
        bench screen "$tag" "$base" "$dir/$tag.jsonl" 24 6 "$i" "$((845371-199084*i))"
        tag=sm_packed$suffix$i
        bench screen "$tag" "$dir/packed$tp.json" "$dir/$tag.jsonl" 24 6 "$i" "$((715099-78308*i))"
    done
    ;;
  joint)
    (cd ..;python -B -m shared_mlp.playoff nominate "$dir/joint$suffix.json" --tp "$tp" --base "$base" --plan "$dir/packed$tp.json" --ordinary "$dir/sm_scan$suffix"{0,1}.jsonl --runs "$dir/sm_packed$suffix"{0,1}.jsonl)
    for i in 0 1;do
        tag=sm_joint$suffix$i
        bench joint "$tag" "$dir/joint$suffix.json" "$dir/$tag.jsonl" 40 12 "$i" "$((383729+547744*i))"
        tag=sm_single$suffix$i
        bench joint "$tag" "$dir/joint$suffix.json" "$dir/$tag.jsonl" 1 12 "$i" "$((259123-99752*i))"
    done
    (cd ..;python -B -m shared_mlp.review freeze "$dir/hold$suffix.json" --plan "$dir/joint$suffix.json" --runs "$dir/sm_joint$suffix"{0,1}.jsonl --single "$dir/sm_single$suffix"{0,1}.jsonl)
    ;;
  confirm)
    mkdir -p "$output"
    cp "$dir/hold$suffix.json" "$output/hold.json"
    for i in 0 1;do
        bench confirm "$label$tp-rotate$i" "$output/hold.json" "$output/rotate$i.jsonl" 40 24 "$i" "$((149653+317440*i))"
        bench confirm "$label$tp-single$i" "$output/hold.json" "$output/single$i.jsonl" 1 24 "$i" "$((627101+322970*i))"
    done
    (cd ..;python -B -m shared_mlp.review publish "$output/routes.json" --plan "$output/hold.json" --runs "$output/"rotate{0,1}.jsonl --single "$output/"single{0,1}.jsonl --csv "$output/results.csv" --routes "$routes")
    ;;
  *) echo "Unknown stage $stage" >&2;exit 1;;
esac
