"""Recheck 272-column projection controls through the runtime on BF16 inputs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from .grid import ROOT, RUNS, read, route

BASE = RUNS / "dec31/down"


def write(plan, data):
    with (BASE / (plan + ".json")).open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")


def anchors():
    trial = defaultdict(list)
    with (ROOT / "stability_summary.csv").open() as f:
        stable = {
            route(int(r["m"])): json.loads(r["spec"])
            for r in csv.DictReader(f)
            if r["accepted"] == "True"
        }
    canonical = json.loads((RUNS / "canonical_grid.json").read_bytes())
    stock = json.loads((RUNS / "isa_base/routes.json").read_bytes())
    for m in range(1, 6):
        key = route(m)
        trial[key].extend(canonical[key])
        assert all(v["reduction"] == 4 for v in trial[key])
        if key in stable:
            assert stable[key] == read("gpu_low_hold")[key]["candidate"]
            trial[key].append(stable[key])
    for plan in ("short_hold", "transfer256_hold", "width_hold"):
        for key, row in read(plan).items():
            for spec in row.values():
                if spec != "stock" and spec not in trial[key]:
                    trial[key].append(spec)
    for k, v in trial.items():
        if k in stock and stock[k] not in v:
            v.insert(0, stock[k])
    print("Controls", len(trial), "configs", sum(map(len, trial.values())))
    write("anchors", trial)


def run(args):
    import torch

    from rdna_linear import ops, strip_down

    from . import bench, controlled

    torch.set_num_threads(2)

    def resolve(spec):
        if spec == "stock":
            return bench.rocm_unquantized_gemm_impl
        fn, cfg = ops.resolve(spec)
        return lambda a, b: fn(a, b, cfg)

    original = bench.check
    outputs = []

    def check(pairs, graphs, gold):
        out = original(pairs, graphs, gold)
        stock = torch.stack(graphs[0][1]).view(torch.int16)
        changes = [
            int(torch.count_nonzero(stock != torch.stack(ys).view(torch.int16)))
            for _, ys in graphs
        ]
        outputs.append(
            {"m": stock.shape[1], "total": stock.numel(), "changed": changes}
        )
        return out

    tag = args.tag
    args.plan = str(BASE / args.plan)
    with patch.object(bench, "select", resolve), patch.object(bench, "check", check):
        controlled.main(args)
    files = [__file__, ops.__file__, strip_down.__file__, BASE / (tag + ".jsonl")]
    with (BASE / (tag + ".bits.json")).open("x") as f:
        json.dump(
            {
                "outputs": outputs,
                "sha": {str(p): controlled.sha(Path(p)) for p in files},
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("plan", nargs="?")
    p.add_argument("--seed", type=int, default=361301)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.tag == "prepare":
        anchors()
    else:
        run(args)
