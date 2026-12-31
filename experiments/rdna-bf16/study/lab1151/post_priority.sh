#!/usr/bin/env bash
# Apply conservative stack vetoes. Freeze the new tables for whole-model checks.
set -euo pipefail
cd "$(dirname "$0")"
python extra_eager.py
for caller in vllm torch;do
    tag=small_$caller
    if test -f runs/$tag.json; then
        ./pair.sh "$tag" "$tag" eager "$caller" 24 714574 --min-m 1
    fi
done
python review.py priority_extra.json --dest runs/priority_extra
./run.sh qstack rotation_check.py qstack --folder runs/priority_extra --rounds 24 --adaptive
python recheck_heads.py qlive runs/priority_extra/results.csv
./pair.sh qlive_cast qlive_heads heads vllm 24 386911
./pair.sh qlive_raw qlive_heads heads vllm 24 931855 --no-cast
python veto.py priority_extra.json priority_checked.json qstack --heads qlive --save
./run.sh qrealg quality.py rdna_linear/routes.json qrealg --actual --ms 1,2,3,4,5,6,7,8,16,512
./run.sh qreale quality.py rdna_linear/eager_routes.json qreale --actual --ms 1,2,3,4,5,6,7,8,16,512
./run.sh smoke_checked -m integration.smoke --compile --limit 6
./run.sh check_checked check_routes.py check_checked --sample
