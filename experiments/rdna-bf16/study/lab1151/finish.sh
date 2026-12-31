#!/usr/bin/env bash
# Final review. A route stays out until all its additional controls pass.
set -euo pipefail
cd "$(dirname "$0")"
test -s runs/broad_review/results.csv
checks=(qstack)
if [[ -f runs/graphs_only ]]; then checks+=(qevents); fi
python pending_rotation.py runs/broad_review/results.csv runs/b_weights "${checks[@]}" rstack
if [[ -f runs/graphs_only ]]; then
    python -c 'import json;assert not json.load(open("runs/b_weights/eager_routes.json"))'
    ./run.sh bstack rotation_check.py bstack --folder runs/b_weights --seed 831533 --rounds 24 --adaptive --modes graph
    python veto.py final.json final_checked.json qstack qevents rstack bstack --save
else
./run.sh bstack rotation_check.py bstack --folder runs/b_weights --seed 831533 --rounds 24 --adaptive
python recheck_heads.py blive runs/broad_review/results.csv --minus qlive
heads=(qlive)
if python -c 'import json;raise SystemExit(not bool(json.load(open("runs/blive_heads.json"))))';then
    ./pair.sh blive_cast blive_heads heads vllm 24 391441
    ./pair.sh blive_raw blive_heads heads vllm 24 871522 --no-cast
    heads+=(blive)
fi
python veto.py final.json before_refresh.json qstack rstack bstack --heads "${heads[@]}" --dest runs/pre_head
python refine_heads.py plan
if python -c 'import json;raise SystemExit(not bool(json.load(open("runs/hlive_heads.json"))))';then
    ./pair.sh hlive_cast hlive_heads heads vllm 24 2185837
    ./pair.sh hlive_raw hlive_heads heads vllm 24 2583471 --no-cast
    python refine_heads.py compare
    if python -c 'import json;raise SystemExit(not bool(json.load(open("runs/hlive_prior.json"))))';then
        for cast in cast raw;do
            flags=()
            seed=3185811
            if [[ $cast == raw ]];then flags+=(--no-cast);seed=3686519;fi
            for part in a b;do
                if [[ $part == b ]];then flags+=(--reverse); ((seed+=160103));fi
                label=hcmp_${cast}_${part}
                ./run.sh "$label" refine_heads.py bench --tag "$label" --seed "$seed" "${flags[@]}"
            done
        done
    fi
    heads+=(hlive)
fi
python refine_heads.py merge
python veto.py refreshed.json final_checked.json qstack rstack bstack --heads "${heads[@]}" --save
fi
./run.sh check_final check_routes.py check_final
./run.sh smoke_final -m integration.smoke --compile --limit 6
./run.sh verified_g quality.py rdna_linear/routes.json verified_g --actual --ms 1,2,3,4,5,6,7,8,16,512
if [[ -f runs/graphs_only ]]; then exit 0; fi
./run.sh verified_e quality.py rdna_linear/eager_routes.json verified_e --actual --ms 1,2,3,4,5,6,7,8,16,512
