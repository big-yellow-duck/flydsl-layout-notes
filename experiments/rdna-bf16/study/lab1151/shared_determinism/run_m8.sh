#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1
shift
[[ $tag =~ ^[a-zA-Z0-9_]+$ ]]
test ! -e "runs/$tag.log"
test ! -e "shared_determinism/$tag.jsonl"
export RDNA_OVERLAY=1 RDNA_SHARED=1 KV_DTYPE=bfloat16
export VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=0
export VLLM_CACHE_ROOT="$PWD/runs/shared_determinism_cache"
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 OMP_NUM_THREADS=4
exec ./run.sh "$tag" shared_determinism/m8_graph.py "$tag" "$@"
