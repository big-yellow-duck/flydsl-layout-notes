#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx1151
exec ../vllm-rdna3-nvfp4/.pixi/envs/default/bin/python -B -m lab1151.shared_determinism.isa_check
