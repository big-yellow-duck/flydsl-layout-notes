#!/usr/bin/env bash
# Launch from the vllm-rdna3-nvfp4 checkout via pixi run --locked bash <script>.
set -eu
root="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
build="$root/native-build"
test "$GPU_ARCHS" = gfx1151
test -d "$ROCM_PATH/include"
test -x "$CONDA_PREFIX/bin/python"
echo "Building $(git rev-parse HEAD) for $GPU_ARCHS in $build"
"$CONDA_PREFIX/bin/python" -c 'import torch; print(torch.__version__, torch.version.hip)'
export VLLM_TARGET_DEVICE=rocm
export TRITON_KERNELS_SRC_DIR="$PWD/.deps/triton_kernels-src/python/triton_kernels/triton_kernels"
test -d "$TRITON_KERNELS_SRC_DIR"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVLLM_TARGET_DEVICE=rocm -DVLLM_PYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DVLLM_PYTHON_PATH="$PWD" -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build "$build" --parallel "${MAX_JOBS:-4}" \
    --target _C_stable_libtorch _moe_C_stable_libtorch cumem_allocator fs_io_C spinloop
