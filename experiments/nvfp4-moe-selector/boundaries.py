"""Check crossover windows on fresh uniform, biased and recorded routes."""

import argparse
from pathlib import Path

from reference import baseline
from routes import load, skew, traces
from sweep import backend, bench, compare, digest, run_file

WINDOWS = {
    "Qwen4": [
        (("DIRECT", "STRIPS"), [3, 4, 5, 6]),
        (("BATCHED", "MIXED", "MEDIUM"), [129, 160, 192, 224, 256]),
        (("MIXED", "MEDIUM"), [320, 384, 512]),
        (("MEDIUM", "LONG"), [1280, 1536, 1792]),
    ],
    "Qwen3": [
        (("BATCHED", "MIXED", "MEDIUM"), [64, 80, 96, 112, 128]),
        (("MIXED", "MEDIUM"), [129, 192, 256, 384, 512]),
        (("MEDIUM", "LONG"), [896, 1024, 1152, 1280, 1536]),
    ],
    "Qwen3.8": [
        (("MIXED", "MEDIUM"), [192, 256, 384, 512]),
        (("MEDIUM", "LONG"), [1536, 1537, 1792, 2048, 2560, 3072, 3584, 4096, 4608]),
    ],
    "Inkling": [
        (("MIXED", "MEDIUM"), [41, 54, 64, 80, 96, 128, 160, 192]),
        (("MEDIUM", "LONG"), [768, 896, 1023, 1024]),
    ],
    "Gemma4": [
        (("STRIPS", "BATCHED"), [3, 4, 5, 6, 8, 10, 12]),
        (("BATCHED", "MIXED", "MEDIUM"), [48, 64, 80, 96, 112, 128]),
        (("MIXED", "MEDIUM"), [129, 160, 192, 256, 384, 512]),
        (("MEDIUM", "LONG"), [513, 640, 768, 896, 1024, 1280, 1536]),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    launch = baseline()
    args = parser.parse_args()
    jobs = {}

    def add(key, model, m, names, path=None):
        h, i, e, k = bench.SHAPES[model]
        orig = launch.workspace_plan(m, k, e, h, i).schedule.name
        var = {orig: (launch, None)}
        for c in names:
            var.setdefault(c, (launch, c))
        jobs[key] = (key, model, m, var, path)

    for model, windows in WINDOWS.items():
        for names, sizes in windows:
            for m in sizes:
                for typ in ("uniform", "biased"):
                    add(typ + "/" + model + "-" + str(m), model, m, names)
    for label, model, m, path in traces():
        if model == "Qwen4" and 3 <= m <= 6:
            add(label, model, m, ("DIRECT", "STRIPS"), path)
        if (model == "Qwen4" and 129 <= m <= 632) or (
            model == "Qwen3" and 100 <= m < 731
        ):
            add(label, model, m, ("MIXED", "MEDIUM"), path)
        if (model == "Qwen4" and 1024 <= m <= 1992) or (
            model == "Qwen3" and 731 <= m <= 1612
        ):
            add(label, model, m, ("MEDIUM", "LONG"), path)

    def call(key, model, m, variants, path):
        data = (
            load(path)
            if path
            else (skew(model, m, m + 631) if key.startswith("biased") else None)
        )
        r = compare(model, m, variants, 20, 202687, data, True)
        r["trace"] = digest(path) if path else None
        return r

    run_file(args.output, dict(bench.metadata(), files=backend(launch)), jobs, call)


if __name__ == "__main__":
    main()
