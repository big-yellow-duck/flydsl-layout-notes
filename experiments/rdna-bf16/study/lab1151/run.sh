#!/usr/bin/env bash
# Execute from any directory. Keep one timed process on this GPU at a time.
set -euo pipefail
lab=$(cd "$(dirname "$0")" && pwd)
shapes=$(dirname "$lab")
workspace=$(dirname "$shapes")
cd "$workspace/vllm-rdna3-nvfp4"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
export PYTHONSAFEPATH=1 PYTHONPATH="$workspace/qwen4-rdna-p0/norm_tree:$lab:$shapes"
if [[ -n "${RDNA_PACKAGE:-}" ]];then
    test -f "$RDNA_PACKAGE/integration/__init__.py"
    export PYTHONPATH="$RDNA_PACKAGE:$PYTHONPATH"
fi
if [[ ${RDNA_OVERLAY:-0} == 1 ]];then
    overlay=$("$lab/overlay.sh")
    export PYTHONPATH="$overlay:$PYTHONPATH"
fi
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export MODEL_PATH="$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22"
exec 9>"$workspace/qwen4-rdna-p0/.device.lock"
flock 9
tag=$1
shift
if [[ "$1" == -m ]]; then
    job=("$@")
else
    job=("$lab/$1" "${@:2}")
fi
printf '%s ' "$(date --iso-8601=seconds)" >> "$lab/runs/commands.log"
printf '%q ' "$tag" "${job[@]}" >> "$lab/runs/commands.log"
printf '\n' >> "$lab/runs/commands.log"
profiler=()
if [[ -n "${COUNTERS:-}" ]]; then
    read -ra counters <<<"$COUNTERS"
    profiler=(rocprofv3 --selected-regions --marker-trace --kernel-trace --hip-graph-trace --pmc "${counters[@]}" -d "$lab/runs/$tag" -o gemm -f csv --)
    # rocprofiler's local working directory is writable here.
    cd "$lab/runs"
elif [[ "${TRACE:-}" == 1 ]]; then
    profiler=(rocprofv3 --selected-regions --marker-trace --kernel-trace --hip-graph-trace --hip-runtime-trace -d "$lab/runs/$tag" -o model -f csv json --)
    cd "$lab/runs"
fi
# Running the absolute interpreter preserves the selected Pixi environment after chdir.
if [[ ${#profiler[@]} -gt 0 ]]; then
    pixi run --manifest-path "$workspace/vllm-rdna3-nvfp4/pixi.toml" --locked --executable -- "${profiler[@]}" python -u "${job[@]}" > "$lab/runs/$tag.log" 2>&1
else
    pixi run --locked --executable -- python -u "${job[@]}" > "$lab/runs/$tag.log" 2>&1
fi
tail -2 "$lab/runs/$tag.log" | cut -c1-200
