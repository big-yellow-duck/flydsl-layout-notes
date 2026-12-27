"""Inputs shared across all workgroup experiments."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "qwen4-bf16-comparison/routing/replays"
EXTRA = {
    "ink256": ("Inkling", 256),
    "ink1k": ("Inkling", 1024),
    "gemma": ("Gemma4", 632),
    "q3": ("Qwen3", 632),
    "q38": ("Qwen3.8", 632),
}
Q3_WINDOWS = {f"q3_{n}": ("Qwen3", n) for n in (513, 811, 1024, 1224, 1536)}
SHORT = {
    "m632": "queue1/mixed-513-1023-p95",
    "m1224": "queue1/mixed-1024-2048-p50",
    "p8027": "queue1/prefill-4097-8192-p50",
    "p2342": "int4/gsm8k-long-3000-p50",
    "p4k": "int4/coding-long-6000-p50",
    "p8h": "queue1/prefill-4097-8192-p95",
}


def suite():
    cases = {}
    for folder in ("queue1", "small", "int4"):
        with (TRACES / folder / "manifest.csv").open() as handle:
            for item in csv.DictReader(handle):
                t = int(item["m"])
                if t > 512:
                    cases[folder + "/" + item["case"]] = ("Qwen4", t)
    assert len(cases) == 42 and all(
        (TRACES / (name + ".npz")).exists() for name in cases
    )
    return {**cases, **EXTRA}


def resolve(names):
    all_cases = suite()
    todo = {}
    for name in names:
        if name in ("all", "medium", "long"):
            for key, (model, t) in all_cases.items():
                is_long = t > (1023 if model == "Inkling" else 1536)
                if name == "all" or is_long == (name == "long"):
                    todo[key] = (model, t)
        else:
            key = SHORT.get(name, name)
            todo[key] = (Q3_WINDOWS if key in Q3_WINDOWS else all_cases)[key]
    return todo
