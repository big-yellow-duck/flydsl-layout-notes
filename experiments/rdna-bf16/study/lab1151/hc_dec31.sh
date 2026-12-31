#!/usr/bin/env bash
# Graph-only HC-up confirmation on the local gfx1151. Keep study inputs immutable.
set -euo pipefail
cd "$(dirname "$0")"
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1
unset TRACE COUNTERS RDNA_PACKAGE RDNA_OVERLAY
study="$PWD/runs/dec31_hc"
label=${1:-initial}
[[ "$label" =~ ^[a-zA-Z0-9_]+$ ]]
dest="$study/$label"
mkdir -p "$dest"
tables=$(realpath "${2:-runs/isa_base/routes.json}")
plan=${3:-}
seed=${4:-788983}
rounds=${5:-24}
inputs="$PWD/runs/hc_inputs"
model="$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22"
test -s "$model/model.safetensors.index.json" && test -s "$inputs/512.safetensors"
python -B - "$dest" "$tables" "$plan" <<'PY'
import json
from pathlib import Path
import sys
dst, controls = map(Path, sys.argv[1:3])
if sys.argv[3]:
    plan = json.loads(Path(sys.argv[3]).read_text())
else:
    source = Path("runs/hc/gfx1151")
    plan = {}
    for selection in ("hold", "width"):
        part = json.loads((source / selection / "graph_live.json").read_text())
        assert not part.keys() & plan.keys()
        plan.update(part)
    assert len(plan) == 36
assert plan and all(k.startswith("gfx1151/") for k in plan)
for name, data in (("routes.json", controls.read_bytes()),
                   ("graph_plan.json", (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())):
    path = dst / name
    if path.exists():
        assert path.read_bytes() == data, f"Study input changed, use a new label for {path}"
    else:
        path.write_bytes(data)
PY
review() { (cd ..; python -B -m hc_gated.review "$@"); }
confirm=("$dest"/graph_confirm{0,1}.jsonl)
rotate=()
extra=()
plan="$dest/graph_plan.json"
for phase in confirm rotate; do
    if [[ $phase == rotate ]]; then
        plan="$dest/graph_rotplan.json"
        review rotate "$plan" --confirm "${confirm[@]}" --check-plan "$dest/graph_plan.json"
        if ! python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$plan"; then break; fi
        rotate=(--rotate "$dest"/graph_rotate{0,1}.jsonl)
        extra=(--rotate)
    fi
    for i in 0 1; do
        flags=()
        if [[ $phase == rotate || $i == 1 ]]; then flags+=(--weights "$model"); fi
        if [[ $i == 1 ]]; then flags+=(--reverse --inputs "$inputs"); fi
        ./run.sh "dec31_hc/$label/graph_$phase$i" -m lab1151.event_trial hc_gated.bench \
            "$dest/graph_$phase$i.jsonl" --plan "$plan" --routes "$dest/routes.json" \
            --seed "$seed" --rounds "$rounds" --aa "${extra[@]}" "${flags[@]}"
        ((seed+=1551161))
    done
done
publish=(publish "$dest/hc_routes.json" --routes "$dest/routes.json" --confirm "${confirm[@]}" "${rotate[@]}" --csv "$dest/graph.csv")
review "${publish[@]}"
review "${publish[@]}" --verify
