#!/usr/bin/env bash
# Replace local build products only. The previous objects are kept for rollback.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./env.sh
"$P" -u probe_native.py --stage
save="$(mktemp -d "$TRACE_ROOT/native-backup.XXXXXX")"
echo "Previous binaries at $save"
names=(_C_stable_libtorch _moe_C_stable_libtorch spinloop cumem_allocator fs_io_C)
for name in "${names[@]}"; do
    file="$name.abi3.so"
    test -s "native-build/$file"
    if git -C "$VLLM_TREE" ls-files --error-unmatch "vllm/$file" >/dev/null 2>&1; then
        echo "Unexpected tracked native object $file" >&2
        exit 1
    fi
    cp -p "$VLLM_TREE/vllm/$file" "$save/$file"
done
rollback() {
    echo "Restoring the previous binaries" >&2
    for path in "$save"/*.so; do
        cp -p "$path" "$VLLM_TREE/vllm/.restoring.so"
        mv "$VLLM_TREE/vllm/.restoring.so" "$VLLM_TREE/vllm/$(basename "$path")"
    done
}
trap rollback ERR
for name in "${names[@]}"; do
    file="$name.abi3.so"
    cp -p "native-build/$file" "$VLLM_TREE/vllm/.$file.new"
    mv "$VLLM_TREE/vllm/.$file.new" "$VLLM_TREE/vllm/$file"
done
"$P" -u probe_native.py
trap - ERR
