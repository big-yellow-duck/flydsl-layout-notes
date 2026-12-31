#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
name=${1:-roofline}
table="$PWD/runs/dec31_pairs/$name.jsonl"
test ! -e "$table"
flags=()
if [[ ${UPPER_TREE:-0} == 1 ]]; then flags+=(--upper "$PWD/runs/dec31_pairs/upper_tree.jsonl"); fi
./run.sh "dec31_pairs/$name" paired_study/calibrate.py "$table" "${flags[@]}" || {
    tail -18 "runs/dec31_pairs/$name.log"
    exit 1
}
python paired_study/roof_report.py "$name"
