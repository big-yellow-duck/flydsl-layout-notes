"""Audit prepared NVFP4 timing records and regenerate the comparison tables on CPU."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RDNA = HERE.parents[1] / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3"
RESULTS = HERE / "results"
MODELS = ("Qwen4", "Qwen3", "Qwen3.8", "Inkling", "Gemma4")
LAYERS = {
    "Qwen4": [1, 8, 64, 316, 632, 8027],
    "Inkling": [1, 16, 256, 1024],
    "Gemma4": [1, 632],
    "Qwen3": [1, 632],
    "Qwen3.8": [1, 632],
}
SHAPES = {
    "Qwen4": (2048, 512, 256),
    "Qwen3": (2048, 768, 128),
    "Qwen3.8": (2560, 640, 512),
    "Inkling": (2304, 1152, 128),
    "Gemma4": (2816, 704, 128),
}
TRACES = {
    1: "decode-m1-p50",
    8: "decode-m8-p50",
    64: "decode-m64-p50",
    316: "mixed-129-512-p50",
    632: "mixed-513-1023-p95",
    8027: "prefill-4097-8192-p50",
}


def load(root, run):
    path = root / (run + ".json")
    if path.is_file():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress((root / (run + ".json.gz")).read_bytes()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(samples, n):
    assert len(samples) == n and all(math.isfinite(v) and v > 0 for v in samples)


def validate(run, report):
    proj = run in ("projection", "confirm")
    solution = RDNA / (
        "format/06-route-palettes/solution.py"
        if proj
        else "w4a16/11-integrated-dispatch/solution.py"
    )
    names = {
        "projection": ["projection"],
        "confirm": ["projection", "confirm"],
        "layers": ["layer", "readers"],
        "windows": ["layer", "readers", "windows"],
    }[run]
    paths = [solution, HERE / "common.py", *(HERE / (name + ".py") for name in names)]
    assert report["sources"] == {p.name: digest(p) for p in paths}, run
    if proj:
        keys = [
            f"{m}/{p}/{r}"
            for m in MODELS
            for p in ("gate_up", "down")
            for r in ("distinct", "repeated")
        ]
    else:
        keys = [f"{m}/{t}" for m, ts in LAYERS.items() for t in ts]
    assert [c["case"] for c in report["cases"]] == keys
    for c in report["cases"]:
        key = c["case"]
        model, case, *_ = key.split("/")
        labels = set(c["steady"])
        h, i, experts = SHAPES[model]
        if proj:
            top = 10 if model == "Qwen3.8" else 8
            assert len(set(c["ids"])) == top
            assert min(c["ids"]) >= 0 and max(c["ids"]) < experts
            assert c["ids"] == c["ids"][:top] * (2 if key.endswith("repeated") else 1)
            assert c["seed"] == 1770 + 2 * MODELS.index(model) + int(case == "down")
            required = {"06", "cache"}
            if run == "projection":
                required.update(
                    f"{op}{shape}"
                    for op in ("w", "s", "ws")
                    for shape in (
                        "64x64",
                        "16x64",
                        "16x128",
                        "16x256",
                        "32x128",
                        "64x128",
                    )
                )
                if case == "gate_up":
                    required.add("pair")
                assert set(c["extra_bytes"]) == required - {"06"}
                n, k = (2 * i, h) if case == "gate_up" else (h, i)
                for method, size in c["extra_bytes"].items():
                    extra = experts * 4096
                    if "x" in method:
                        width = int(method.split("x")[1])
                        padding = (-k) % width
                        extra += (
                            experts
                            * n
                            * padding
                            * (
                                (8 if "w" in method else 0)
                                + (1 if "s" in method else 0)
                            )
                            // 16
                        )
                    assert size == extra, (key, method)
        else:
            t = int(case)
            assert c["seed"] == 3682 + MODELS.index(model) * 10000 + t
            if model == "Qwen4":
                path = (
                    HERE.parent
                    / "qwen4-bf16-comparison/routing/replays/queue1"
                    / (TRACES[t] + ".npz")
                )
                assert c["trace"] == digest(path)
            else:
                assert c["trace"] is None
            required = {"11", "cache", "gate", "down", "both", "weights", "scales"}
            if run == "windows":
                required.add("window")
                assert 1 <= c["active"] <= experts
                assert c["copies"] == math.ceil(
                    64 * 2**20 / (c["active"] * 3 * h * i * 9 // 16)
                )
                check(c["window_setup_us"], 5)
            else:
                required.update(["pair", "short", "wide"])
                if (
                    model == "Qwen4"
                    and t <= 316
                    or model in ("Qwen3", "Qwen3.8")
                    and t == 1
                ):
                    required.update(["four", "four_panels"])
                assert set(c["errors"]) == required
                for name, errors in c["errors"].items():
                    assert len(errors) == 2 and all(
                        math.isfinite(x) and x >= 0 for x in errors
                    )
                    if not name.startswith("four"):
                        assert errors == [0, 0]
        assert labels == required, (key, labels ^ required)
        for v in c["steady"].values():
            check(v, {"confirm": 20, "windows": 24}.get(run, 2 * len(labels)))
        if run in ("projection", "layers"):
            assert set(c["setup"]) == labels - {"11", "06"}
            for v in c["setup"].values():
                check(v, 5)
        for boundary in ("single", "reuse16"):
            if run != "windows" and (boundary == "single" or run == "confirm"):
                assert set(c[boundary]) == labels
                for v in c[boundary].values():
                    check(v, 20 if run == "confirm" else 6)


def rows(run, report):
    stock = "06" if run in ("projection", "confirm") else "11"
    for c in report["cases"]:
        for boundary in ("steady", "single", "reuse16"):
            if boundary not in c:
                continue
            for label, values in c[boundary].items():
                if label == stock:
                    continue
                ref = stock if label == "cache" or boundary != "steady" else "cache"
                base = c[boundary][ref]
                a, b = stats.median(base), stats.median(values)
                wins = sum(v < u for u, v in zip(base, values, strict=True))
                cost = c.get("setup", {}).get(
                    label, c.get("window_setup_us") if label == "window" else None
                )
                yield {
                    "run": run,
                    "case": c["case"],
                    "boundary": boundary,
                    "baseline": ref,
                    "variant": label,
                    "before_us": round(a, 4),
                    "after_us": round(b, 4),
                    "saved_pct": round(100 * (1 - b / a), 4),
                    "wins": wins,
                    "rounds": len(values),
                    "setup_us": round(stats.median(cost), 3)
                    if cost and boundary == "steady"
                    else "",
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions are required")
    records = []
    device = None
    inputs = {}
    for run in ("projection", "confirm", "layers", "windows"):
        data = load(args.results, run)
        if device is None:
            device = data["device"]
        assert data["device"] == device and device["arch"] == "gfx1151"
        validate(run, data)
        for c in data["cases"]:
            signature = c["seed"], c.get("ids"), c.get("trace")
            assert inputs.setdefault(c["case"], signature) == signature
        records.extend(rows(run, data))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    dest = args.results / "comparisons.csv"
    if args.write:
        dest.write_text(table.getvalue())
    assert dest.read_text() == table.getvalue()
    groups = defaultdict(list)
    for r in records:
        if r["boundary"] == "steady" or r["run"] == "confirm":
            groups[r["run"], r["boundary"], r["variant"]].append(r)
    for key, group in groups.items():
        savings = [r["saved_pct"] for r in group]
        faster = sum(d > 0 for d in savings)
        print(
            *key,
            f"{faster}/{len(group)} lower medians",
            f"{stats.median(savings):+.2f}% median savings",
            f"{sum(r['wins'] for r in group)}/{sum(r['rounds'] for r in group)} paired wins",
        )
    print("Verified", len(records), "comparisons")


if __name__ == "__main__":
    main()
