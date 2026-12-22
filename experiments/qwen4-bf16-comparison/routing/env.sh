# Source from the directory containing this script.
route_dir="$(cd "$(dirname "$(realpath "$BASH_SOURCE")")" && pwd)"
export TRACE_ROOT="$route_dir"
VLLM_TREE="${VLLM_TREE:-$(cd "$route_dir/../../../../vllm-rdna3-nvfp4" && pwd)}"
export P="$VLLM_TREE/.venv/bin/python"
export PYTHONPATH="$VLLM_TREE"
export OMP_NUM_THREADS=5 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ROCM_USE_AITER=0
unset VLLM_USE_V2_MODEL_RUNNER
export VLLM_ROCM_MOE_PADDING=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=INFO
export VLLM_HOST_IP=127.0.0.1
export MKL_NUM_THREADS=4
export H="$HOME/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8"
export J="$HOME/.cache/huggingface/hub/models--intel-ai--Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/snapshots/98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d"
cd "$route_dir"
export TRITON_CACHE_AUTOTUNING=0
export VLLM_ROCM_USE_SKINNY_GEMM=1
