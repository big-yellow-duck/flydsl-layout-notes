#!/usr/bin/env bash
# Register graph-only HC routes from an isolated package and exercise the worker.
set -euo pipefail
cd "$(dirname "$0")"
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1
unset TRACE COUNTERS RDNA_PACKAGE RDNA_OVERLAY
label=${1:?study label}
[[ "$label" =~ ^[a-zA-Z0-9_]+$ ]]
op=${2:-all}
[[ $op == @(stage|profile|stack|check|all) ]]
tag="dec31_hc/$label"
dest="$PWD/runs/$tag"
test -s "$dest/hc_routes.json"
export RDNA_PACKAGE="$dest/package"
tables="$RDNA_PACKAGE/lab1151/rdna_linear"
mkdir -p "$RDNA_PACKAGE/integration" "$tables"
stage() {
    local target="$2/${1##*/}"
    if [[ -e "$target" ]]; then cmp "$1" "$target"; else cp "$1" "$target"; fi
}
for script in ../integration/*.py; do
    stage "$script" "$RDNA_PACKAGE/integration"
done
for f in hc_routes routes; do stage "$dest/$f.json" "$tables"; done
python -B - "$tables" <<'PY'
from pathlib import Path
import sys, json
tables = Path(sys.argv[1])
assert {p.name for p in tables.glob("*.json")} == {"hc_routes.json", "routes.json"}
assert json.loads((tables / "hc_routes.json").read_text())
PY
if [[ $op == check || $op == all ]]; then
    ./run.sh "$tag/check" -m hc_gated.check --plan "$dest/hc_routes.json"
fi
if [[ $op == profile || $op == all ]]; then
    test ! -e "$dest/profile"
    COUNTERS="SQ_WAVES_sum SQ_INSTS_ALL_sum FETCH_SIZE" \
        ./run.sh "$tag/profile" -m integration.hc_smoke --compile --profile
    (cd ..; python -B -m hc_gated.counters "$dest/profile" gfx1151 --tables "$tables")
fi
if [[ $op == stack || $op == stage || $op == all ]]; then
    # The original replay reads runs/hc_inputs relative to its script.
    # Give a byte-identical copy the BF16-only captures in its private directory.
    inputs="$PWD/runs/dec31/bf16/hc"
    for m in {1..8} 16 24 32 40 48 56 64 128 256 512; do
        test -s "$inputs/$m.safetensors"
    done
    stage hc_stack.py "$dest"
    mkdir -p "$dest/runs"
    if [[ ! -e "$dest/runs/hc_inputs" ]]; then
        ln -s "$inputs" "$dest/runs/hc_inputs"
    fi
    test "$(realpath "$dest/runs/hc_inputs")" == "$(realpath "$inputs")"
fi
if [[ $op == stack || $op == all ]]; then
    test ! -e "$dest/stack0.jsonl"
    test ! -e "$dest/stack1.jsonl"
    ./run.sh "$tag/stack0" "runs/$tag/hc_stack.py" "$dest/stack0" --rounds 24 --seed 13122991
    ./run.sh "$tag/stack1" "runs/$tag/hc_stack.py" "$dest/stack1" --rounds 24 --seed 17298847 --reverse
    python -B hc_stack_report.py "$tag/stack0" "$tag/stack1" --tables "$tables" -o "$dest/stack.csv"
fi
