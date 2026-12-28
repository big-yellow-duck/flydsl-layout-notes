"""Check the vLLM draft's source identities and combine independent layer runs."""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import geometric_mean, median

from integration import layer_results
from workload import MODELS, MS, RESULTS

ARCHIVE = RESULTS / "upstream.json.gz"


def collect(checkout, paths):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args])

    head = git("rev-parse", "HEAD").decode().strip()
    runs = [json.loads(path.read_text()) for path in paths]
    root = "vllm/model_executor/kernels/linear"
    files = {
        "registry": "__init__.py",
        "torch": "fp8/pytorch.py",
        "bridge": "fp8/rdna3_flydsl.py",
        "selector": "fp8/rdna3/config_selector.py",
        "kernel": "fp8/rdna3/kernel.py",
        "runtime": "fp8/rdna3/runtime.py",
    }
    for tag, name in files.items():
        expected = hashlib.sha256(git("show", f"{head}:{root}/{name}")).hexdigest()
        for run in runs:
            assert (run | run["sources"])[tag] == expected, name
    return {"head": head, "runs": runs}


def combine(runs):
    assert len({run["seed"] for run in runs}) == len(runs)
    for field in (
        "rounds",
        "device",
        "python",
        "vllm",
        "selector",
        "kernel",
        "runtime",
    ):
        assert all(run[field] == runs[0][field] for run in runs)
    tables = [list(layer_results(run)) for run in runs]
    for group in zip(*tables, strict=True):
        row = group[0]
        out = {k: row[k] for k in ("key", "m", "n", "k")}
        assert all(out.items() <= r.items() for r in group)
        for name in ("torch_us", "flydsl_us", "flydsl_pct", "flydsl_hardware_pct"):
            out[name] = median(r[name] for r in group)
        out["speedup"] = out["torch_us"] / out["flydsl_us"]
        out["low_pct"] = min(r["flydsl_pct"] for r in group)
        out["high_pct"] = max(r["flydsl_pct"] for r in group)
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path)
    p.add_argument("--layers", nargs="+", type=Path)
    args = p.parse_args()
    if bool(args.checkout) != bool(args.layers):
        p.error("pass both --checkout and --layers when importing new runs")
    if args.layers:
        data = collect(args.checkout, args.layers)
    else:
        data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    runs = data["runs"]
    rows = list(combine(runs))
    if args.layers:
        raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
    with (RESULTS / "upstream.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
            )
    print(data["head"], "seeds", [run["seed"] for run in runs])
    core = [r for r in rows if r["m"] in MS]
    groups = {
        model: [r for r in core if r["key"].startswith(model + ".")] for model in MODELS
    }
    groups["All"] = core
    print("| Model | Cases | ≥85% | Mean | Hardware estimate | Min | vs Torch |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model, cases in groups.items():
        values = [r["flydsl_pct"] for r in cases]
        hardware = geometric_mean(r["flydsl_hardware_pct"] for r in cases)
        ratio = geometric_mean(r["speedup"] for r in cases)
        print(
            f"| {model} | {len(cases)} | {sum(v >= 85 for v in values)} "
            f"| {geometric_mean(values):.2f}% | {hardware:.2f}% "
            f"| {min(values):.2f}% | {ratio:.3f}× |"
        )


if __name__ == "__main__":
    main()
