#!/usr/bin/env bash
# One GPU process per race. Each pass reacquires the APU lock via run.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export KV_DTYPE=bfloat16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
root="$PWD/runs/dec31_pairs"
routes="${ROUTES:-$PWD/runs/isa_base/routes.json}"
stage=$1
name=$2
seed=$3
trials() {
    local job=$1 plan=$2 ordinal=$3
    shift 3
    local tag="dec31_pairs/$job"
    local flags=()
    if (( ordinal % 2 )); then flags+=(--reverse); fi
    ./run.sh "$tag" paired_study/trials.py "$root/$job.jsonl" \
      --routes "$routes" --plan "$root/$plan.json" --seed "$((seed + 130061 * ordinal))" \
      "${flags[@]}" "$@" || { tail -25 "$root/$job.log"; return 1; }
}
case "$stage" in
    double-screen)
        trials "${name}0" "$name.valid" 0 --rounds "${ROUNDS:-12}" --second "$root/${name}1.jsonl" ;;
    screen)
        for i in 0 1; do
            trials "$name$i" "$name.valid" "$i" --rounds "${ROUNDS:-12}"
        done ;;
    holds)
        for i in 0 1; do
            trials "$name.confirm$i" "$name" "$i" --rounds "${ROUNDS:-24}"
        done
        python paired_study/review.py rotate "$name" --routes "$routes"
        if ! grep -qx '{}' "$root/$name.rotation.json"; then
            for i in 0 1; do
                trials "$name.rotate$i" "$name.rotation" "$((i+2))" --rounds "${ROUNDS:-24}" --rank "$i"
            done
        fi
        python paired_study/review.py publish "$name" --routes "$routes" ;;
    *) exit 2 ;;
esac
