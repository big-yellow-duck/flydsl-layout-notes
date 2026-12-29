#!/usr/bin/env bash
# Run from the repository root on the R9700 used for this study.
set -euo pipefail
p=experiments/nvfp4-moe-rdna4
render=/dev/dri/by-path/pci-0000:72:00.0-render
if [[ ${ROCR_VISIBLE_DEVICES:-} != 1 || ! -c $render ]]; then
    echo "Expected ROCR_VISIBLE_DEVICES=1 and GPU 1 at PCI 0000:72:00.0" >&2
    exit 1
fi
kind=${1:?Specify stream or layer}
directory=${2:?Specify a new directory for raw profiler output}
out=${3:?Specify a new path for the summarized JSONL}
shift 3
test ! -e "$out"
case "$kind" in
    stream) source=stream_profile.py ;;
    layer) source=profile_layer.py ;;
    *) echo "Expected stream or layer" >&2; exit 1 ;;
esac
mkdir "$directory"
for tag in read write; do
    if [[ $tag = read ]]; then
        fields=(FETCH_SIZE)
    else
        fields=(GL2C_EA_WRREQ_sum GL2C_EA_WRREQ_64B_sum)
    fi
    python experiments/rdna4-w4a8-prefetch/with_profiling_clocks.py "$render" \
        timeout -k 20s 300s pixi run --frozen rocprofv3 --selected-regions -d "$directory/$tag" \
        -o layer --output-format csv --pmc "${fields[@]}" -- \
        python "$p/$source" "$directory/$tag.jsonl" "$@"
done
if [[ $kind = stream ]]; then
    pixi run --frozen python "$p/$source" "$out" --summarize "$directory"
else
    pixi run --frozen python "$p/counters.py" "$directory" "$out"
fi
