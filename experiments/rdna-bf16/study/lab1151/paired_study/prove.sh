#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
name=$1
profile=${2:-proof}
base="$PWD/runs/dec31_pairs/$name"
routes="${ROUTES:-$PWD/runs/isa_base/routes.json}"
extra=()
if [[ ${WITH_ADAPTER:-0} == 1 ]]; then extra+=(--with-adapter); fi
../../vllm-rdna3-nvfp4/.pixi/envs/default/bin/python -B paired_study/stage.py "$name" --routes "$routes" --audit "${extra[@]}"
test ! -d "$base/$profile"
export RDNA_PACKAGE="$base/stage"
COUNTERS="SQ_WAVES_sum SQ_INSTS_ALL_sum FETCH_SIZE" \
  ./run.sh "dec31_pairs/$name/$profile" paired_study/proof.py --profile --compile || {
  tail -26 "$base/$profile.log"
  exit 1
}
ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx1151 \
  ../../vllm-rdna3-nvfp4/.pixi/envs/default/bin/python -B paired_study/counters.py "$name" "$profile"
