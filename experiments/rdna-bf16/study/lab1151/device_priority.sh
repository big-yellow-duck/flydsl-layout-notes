#!/usr/bin/env bash
# Repeat the frozen pilots with GPU events. The two callers can be issued
# independently while the APU lock in run.sh serializes each GPU process.
set -euo pipefail
cd "$(dirname "$0")"
scope=${1:?primary or wide}
[[ $scope == primary || $scope == wide ]]
exec 7>"runs/.device_priority_$scope.lock"
flock 7
complete="runs/device_priority_${scope}.done"
if [[ -s $complete ]]; then sha256sum --quiet --check "$complete"; exit; fi
files=(graph_events.py evaluate.py graph_priority.py)
while read -r tag plan caller seed; do
    ./pair.sh "$tag" "$plan" graph "$caller" 24 "$seed" --full --min-rounds 12
    files+=("runs/$plan.json" "runs/${tag}_"{a,b}.{json,jsonl})
done < <(python -B graph_priority.py "$scope")
[[ ${#files[@]} -eq 13 ]]
if [[ $scope == primary ]]; then
    python -B graph_priority.py verify
    ./run.sh qevents rotation_check.py qevents --folder runs/priority_device --seed 307075 --modes graph --rounds 24 --adaptive --reverse
    python -B veto.py priority_events.json priority_device_checked.json qstack qevents --dest runs/device_checked
    files+=(runs/qevents.jsonl priority_events.json)
fi
sha256sum "${files[@]}" > "$complete.tmp"
mv "$complete.tmp" "$complete"
