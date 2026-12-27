#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6 FLYDSL_GPU_ARCH=gfx1151
args=(--vllm --only gather vllm-triton --nodes 2 --case 16,2048,256,512,8,balanced --case 16,2048,256,512,8,skewed --case 1,2048,256,512,8,balanced --case 64,2048,256,512,8,balanced)
python_bin="${VLLM_TREE:-../../../vllm-rdna3-nvfp4}/.venv/bin/python"
"$python_bin" q4compare.py "${args[@]}" --rounds 5 --iterations 3 > rerun-direct-and-graph.json
"$python_bin" q4confirm.py "${args[@]}" --rounds 11 --iterations 6 > rerun-graph.json
