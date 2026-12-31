#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
name=$1
tag=${2:-stack}
folder="$PWD/runs/dec31_pairs/$name"
export RDNA_PACKAGE="$folder/stage"
test ! -e "$folder/$tag.jsonl"
./run.sh "dec31_pairs/$name/$tag" paired_study/stack.py "$folder/$tag.jsonl" "${@:3}" || {
    tail -25 "$folder/$tag.log"
    exit 1
}
python -B paired_study/stack_report.py "$name" "$tag"
