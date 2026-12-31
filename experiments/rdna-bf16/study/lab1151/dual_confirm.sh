#!/usr/bin/env bash
# Confirm the fast pair against BOTH stock and the final independent ranks.
# Keep the trial names stable for audit. Change the prefix when controls change.
set -euo pipefail
cd "$(dirname "$0")"
family=$1
stage=$2
folder=$3
extra=()
case "$family" in
    gdn) base=dual; seed=918593;;
    qsa) base=qsa; seed=725917; extra+=(--qsa);;
    *) exit 2;;
esac
size=final
if [[ $stage == final ]];then ((seed+=59123871));size=full;fi
test -s runs/${base}_${size}.json
out=${family}_${stage}
selector="$PWD/$folder/routes.json"
test -s "$selector"
for part in confirm rotate;do
    case "$part" in
        confirm) plan=$PWD/runs/${base}_${size}.json;;
        rotate)
            plan=$PWD/runs/${out}_rotation.json
            python ../lab1100/pair_plan.py rotate "$plan" runs/${out}_confirm{0,1}.jsonl
            if ! python -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1])))' "$plan";then
                touch runs/${out}_rotate{0,1}.jsonl
                break
            fi
            extra+=(--real)
            ;;
    esac
    for i in 0 1;do
        tag=${out}_${part}$i
        flags=()
        if [[ $i == 1 ]];then flags+=(--reverse);fi
        if [[ $part == rotate && $i == 0 ]];then flags+=(--captured);fi
        ./run.sh "$tag" dual.py "$PWD/runs/$tag.jsonl" --plan "$plan" --routes "$selector" --seed "$seed" --aa --rounds 24 "${flags[@]}" "${extra[@]}"
        ((seed+=138973))
    done
done
python ../lab1100/pair_export.py --family "$family" --routes "$selector" --confirm "runs/${out}_confirm0.jsonl" "runs/${out}_confirm1.jsonl" --rotate "runs/${out}_rotate0.jsonl" "runs/${out}_rotate1.jsonl" --out "$folder/${family}_pair_routes.json" --csv "runs/${out}.csv"
