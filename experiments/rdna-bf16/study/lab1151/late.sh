#!/usr/bin/env bash
# The large-column experiments have their own controls. Only the best options
# from these screens can enter the subsequent independent graph trials.
set -euo pipefail
cd "$(dirname "$0")"
python specialize.py --late
python ../preflight.py runs/special_late_raw.json
(
cd ../../vllm-rdna3-nvfp4; export ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx1151 PYTHONPATH="$PWD/../rdna-bf16-shapes" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; lab="$PYTHONPATH/lab1151"; nice -n 17 pixi run --locked --executable -- python -u "$lab/isa.py" "$lab/runs/isa_special_late.csv" "$lab/runs/special_late_raw.json"
)
python specialize.py --late --prune
./run.sh special_late explore.py special_late --plan special_late_grid --ids all --ms 1,2,3,4,5,6,7,8,16,32,64,128,256,512,1024,1856,2048,4096,6336,8192 --rounds 4 --mib 160 --max-copies 3 --compact --compact-all --ncheck --seed 492891
python - <<'PY'
from plans import rows,runs
import json
plan=json.loads((runs/'special_late_grid.json').read_text())
assert set(plan)=={r["route"] for r in rows(['special_late'])}
print("Later specializations",len(plan))
PY
