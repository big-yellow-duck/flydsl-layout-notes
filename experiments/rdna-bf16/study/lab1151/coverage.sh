#!/usr/bin/env bash
# Discovery only. Each shape/stride gets its own candidates and controls.
set -uo pipefail
cd "$(dirname "$0")"
./run.sh dense explore.py dense --plan dense_grid --ids all --ms 1,2,3,4,5,6,7,8,16,32,64,128 --rounds 6 --mib 192 --max-copies 12 --ncheck
./run.sh compact explore.py compact --plan compact_grid --ids 32,33,54,70,131,147 --ms 1,2,3,4,5,6,7,8,16,32,64,128,256,512,1024,1856,2048,4096,6336,8192 --rounds 6 --mib 192 --max-copies 12 --ncheck --compact --compact-all
./run.sh heads explore.py heads --plan heads_grid --ids all --ms 1,2,3,4,5,6,7,8,16,32,64,128 --rounds 5 --mib 160 --max-copies 4 --ncheck --compact
./run.sh long explore.py long --plan long_grid --ids all --ms 256,512,1024,1856,2048,4096,6336,8192 --rounds 4 --max-copies 1 --ncheck
./run.sh longhead explore.py longhead --plan longhead_grid --ids all --ms 256,512,1024,1856,2048,4096,6336,8192 --rounds 3 --max-copies 1 --ncheck
./run.sh coverage matrix.py p0 p0large dense compact heads long longhead
grep -q 'measured 3800 missing 0' runs/coverage.log
