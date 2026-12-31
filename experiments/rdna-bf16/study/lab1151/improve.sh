#!/usr/bin/env bash
# Independent follow-up trials. Preserve all accepted routes until every
# additional kernel has passed duplicate controls and checkpoint rotations.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f runs/graphs_only ]]; then ./device_priority.sh primary; fi
for extra in oblong addons ahead transfer special vector vector_plus head_band quadrant quad_order quad_more hc_tiles hc_long panel_mix panel_transfer wave_transfer strip_try strip_low canonical; do
    if [[ -s runs/$extra.jsonl ]] && python - "$extra" <<'CHECK'
import json, sys
from pathlib import Path
name = "runs/" + sys.argv[1]
seen = {json.loads(l)["route"] for l in Path(name + ".jsonl").read_text().splitlines()}
raise SystemExit(seen != set(json.loads(Path(name + "_grid.json").read_text())))
CHECK
    then
        set -- "$@" "$extra"
    fi
done
echo "Challengers $*"
python improve.py collect "$@"
for row in "v vllm 513493" "f torch 530265"; do
    read -r letter caller seed <<<"$row"
    tag=r${letter}
    if ! python -c "import json,sys;sys.exit(not bool(json.load(open('runs/${tag}pool.json'))))";then continue;fi
    ./run.sh "${tag}trial" evaluate.py "${tag}trial" "${tag}pool" --full --prior --duplicate --rounds 12 --adaptive --seed "$seed" --caller "$caller"
done
python improve.py nominate
for row in "rvg graph vllm 894311" "rfg graph torch 936623" "rve eager vllm 935291" "rfe eager torch 891327"; do
    read -r tag mode caller seed <<<"$row"
    if ! python -c "import json,sys;sys.exit(not any(v['plan']=='$tag' for v in json.load(open('runs/r_groups.json'))))";then continue;fi
    if [[ $mode == graph ]]; then opt=(--full); else opt=(--min-m 1);fi
    ./pair.sh "$tag" "$tag" "$mode" "$caller" 24 "$seed" "${opt[@]}"
done
python improve.py rotation
rotation=()
checks=(qstack)
heads=(--heads qlive)
if [[ -f runs/graphs_only ]]; then
    rotation=(--modes graph)
    checks+=(qevents)
    heads=()
fi
./run.sh rstack rotation_check.py rstack --folder runs/r_weights --seed 788640 --rounds 24 --adaptive --reverse "${rotation[@]}"
python improve.py merge
python veto.py improved.json improved_checked.json "${checks[@]}" rstack "${heads[@]}" --dest runs/r_checked
