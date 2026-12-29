#!/usr/bin/env bash
# Bound each profiler process and isolate the counter data for each batch.
set -euo pipefail
p=experiments/nvfp4-moe-rdna4
directory=${1:?Specify a new directory for the raw profiler files}
out=${2:?Specify a new path for the summarized JSONL}
shift 2
test ! -e "$out"
mkdir "$directory"

for model in Qwen4 Qwen3 Qwen3.8 Inkling Gemma4; do
    for group in short long; do
        if [[ $group == short ]]; then
            sizes=(1 2 4 8 16 32 64 128)
        else
            sizes=(256 512 1024 2048 4096 8192)
        fi
        stem="$directory/$model-$group"
        bash "$p/profile.sh" layer "$stem" "$stem.jsonl" \
            --models "$model" --ms "${sizes[@]}" "$@"
        if [[ ! -f "$directory/combined" ]]; then
            cp "$stem.jsonl" "$directory/combined"
        else
            cmp <(head -n 1 "$directory/combined") <(head -n 1 "$stem.jsonl")
            tail -n +2 "$stem.jsonl" >> "$directory/combined"
        fi
    done
done
test "$(wc -l < "$directory/combined")" = 71
cp -n "$directory/combined" "$out"
