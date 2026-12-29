"""Rebuild shapes.csv from a vLLM checkout and the additional model shapes."""

import csv
import runpy
import sys
from collections import defaultdict
from pathlib import Path

shapes = defaultdict(list)


def add(n, k, name, kind):
    shapes[n, k].append((name, kind))


for name, n, k in [
    ("Qwen3-30B-A3B", 151936, 2048),
    ("Qwen3-4B", 151936, 2560),
    ("Qwen4-35B-A3B / Qwen3.6-35B-A3B", 248320, 2048),
    ("Llama3-8B", 128256, 4096),
    ("Mistral-7B / Llama2-7B", 32000, 4096),
    ("Qwen3.5-9B", 248320, 4096),
    ("Qwen3.8-27B", 248320, 5120),
    ("Gemma4-26B-A4B", 262144, 2816),
    ("Gemma4-31B", 262144, 5376),
    ("Muse-Glimmer-1.5-30B", 202048, 6656),
    ("Llama3-70B", 128256, 8192),
]:
    for tp in (1, 2):
        add(n // tp, k, name + " TP" + str(tp), "head")
add(32320, 5120, "DSpark draft TP4", "head")
for n, k, name in [
    (5120, 2048, "Qwen3-30B-A3B QKV"),
    (2048, 4096, "Qwen3-30B-A3B O"),
    (6144, 2560, "Qwen3-4B QKV"),
    (2560, 4096, "Qwen3-4B O"),
    (19456, 2560, "Qwen3-4B gate-up"),
    (2560, 9728, "Qwen3-4B down"),
    (2048, 7168, "vLLM guard small"),
]:
    add(n, k, name, "dense")
bench = runpy.run_path(str(Path(sys.argv[1]) / "benchmarks/kernels/weight_shapes.py"))[
    "WEIGHT_SHAPES"
]
for name, entries in bench.items():
    for (k, n), d in entries:
        for tp in (1, 2):
            add(
                n // (tp if d else 1),
                k // (1 if d else tp),
                name + " TP" + str(tp),
                "dense",
            )
with open("shapes.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "n", "k", "kind", "source"])
    for i, ((n, k), aliases) in enumerate(shapes.items()):
        w.writerow(
            [i, n, k, aliases[0][1], " | ".join(dict.fromkeys(a[0] for a in aliases))]
        )
print(len(shapes))
