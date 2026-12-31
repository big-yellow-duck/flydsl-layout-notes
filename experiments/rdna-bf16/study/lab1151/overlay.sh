#!/usr/bin/env bash
# Isolated copy of the P0 + Octave tree for the optional serial GDN and QSA call sites.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../qwen4-rdna-p0/norm_tree" && pwd)
file=vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
patches=("$here/../integration/gdn.patch" "$here/../integration/qsa.patch")
if [[ ${RDNA_HC:-0} == 1 ]];then patches+=("$here/../integration/hc.patch"); fi
if [[ ${RDNA_SHARED:-0} == 1 ]];then
    patches+=("$here/../integration/shared.patch")
    for mod in model_executor/models/qwen3_moe.py models/qwen4_exp/amd/model.py;do
        test -f "$root/vllm/$mod" && test ! -L "$root/vllm/$mod"
    done
fi
test -f "$root/$file" && test ! -L "$root/$file"
stamp=$(cat "$root/rev" "$root/$file" "${patches[@]}" "$here/../../qwen4-rdna-p0/complete.patch" | sha256sum |cut -c1-16)
overlay="$here/runs/overlay-$stamp"
if [[ ! -d "$overlay" ]];then
    stage=$(mktemp -d "$here/runs/overlay.tmp.XXXXXX")
    cp -a --reflink=auto "$root"/. "$stage"/
    git -C "$stage" apply --check "${patches[@]}"
    git -C "$stage" apply "${patches[@]}"
    grep -q 'from integration.gdn import project' "$stage/$file"
    mv -T "$stage" "$overlay"
fi
git -C "$overlay" apply --reverse --check "${patches[@]}"
printf '%s\n' "$overlay"
