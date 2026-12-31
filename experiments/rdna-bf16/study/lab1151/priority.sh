#!/usr/bin/env bash
# Fit on exploration data before separate, frozen graph and eager confirmations.
set -euo pipefail
cd "$(dirname "$0")"
tags=(p0 p0large direct_pilot prefill_pilot wide_pilot packs skinny_b panels macro)
if test -s runs/fixed.jsonl; then tags+=(fixed); fi
for tag in "${tags[@]}"; do test -s "runs/$tag.jsonl"; done
python supplement.py qmore --tags "${tags[@]}" --known p0trial rotation_1
python supplement.py qfmore --tags "${tags[@]}" --known p0function --caller torch
./run.sh qt evaluate.py qt qmore --full --prior --duplicate --rounds 12 --seed 32133 --adaptive
./run.sh qtf evaluate.py qtf qfmore --full --duplicate --rounds 12 --seed 32137 --adaptive --caller torch
python finalists.py qgraphs p0trial rotation_1 qt --threshold=.003
python finalists.py qfunc p0function qtf --caller torch --threshold=.003
python finalists.py qeager p0trial rotation_1 qt --dense --threshold=.01
python finalists.py qfunceager p0function qtf --caller torch --dense --threshold=.01
./pair.sh qg qgraphs graph vllm 24 732310 --full
./pair.sh qf qfunc graph torch 24 742314 --full
./pair.sh qe qeager eager vllm 24 741339
./pair.sh qfe qfunceager eager torch 24 721228
python review.py priority.json --save
./run.sh smoke_p0 -m integration.smoke --compile --limit 5
./run.sh check_p0 check_routes.py check_p0 --sample
