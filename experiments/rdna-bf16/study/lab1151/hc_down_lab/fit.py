"""Run selected 80-operand worker graphs beside duplicate weight-only readers."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from statistics import median

from lab1151.sequence_report import report

from .grid import ROOT, read, records, route, save
from .read_report import WEIGHT_BYTES


def run(args):
    import flydsl.expr as fx
    import numpy as np
    import torch
    from checkpoint import loaded
    from vllm.config import VllmConfig, set_current_vllm_config

    from hc_gated import bench as harness
    from lab1151.isa import inspect_code

    from . import bench, event_graph, read_down

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    os.environ["FLYDSL_GPU_ARCH"] = "gfx1151"
    choices = read("read_installed")
    plan = read(args.plan)
    for key, entry in plan.items():
        assert choices[key] == "stock"
        choices[key] = entry["candidate"]
    assert all(s != "stock" for s in choices.values())
    params = dict(read_down.schedules())[args.reader]
    digest = sha256()
    for f in (
        __file__,
        bench.__file__,
        event_graph.__file__,
        read_down.__file__,
        harness.__file__,
        ROOT / (args.plan + ".json"),
        ROOT / "read_installed.json",
    ):
        digest.update(Path(f).read_bytes())
    torch.manual_seed(args.seed)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
    ):
        weights = loaded(155, "cuda")
        assert len(weights) == 80
        data = torch.stack([w.view(torch.int32) for w in weights]).cpu().numpy()
        reference = read_down.expected(
            np.bitwise_xor.reduce(data.reshape(80, 272, 32, 128), axis=3), params
        )
        del data
        reader, invoke = read_down.compile_kernel(
            weights[0], params, fx.Stream(torch.cuda.current_stream())
        )
        reader_id = inspect_code(reader)["digest"]
        readouts = []
        group = [(None, w, None) for w in weights]
        for _ in range(2):
            g, ys = harness.capture(invoke, group)
            for y in ys:
                y.fill_(1234567)
            g.replay()
            assert np.array_equal(torch.stack(ys).squeeze(-1).cpu().numpy(), reference)
            readouts.append((g, ys))
        evict = torch.randn(32 << 20, device="cuda")
        results = {}
        for m in sorted(range(1, 9), reverse=args.reverse):
            key = route(m)
            spec = choices[key]
            pairs, gold = bench.inputs(m, weights, 80)
            graphs = [bench.capture(pairs, s) for s in ("stock", spec)]
            errors, diff = bench.check(pairs, graphs, gold)
            trials = event_graph.trial(readouts + graphs, 24, args.seed + m, evict, 80)
            results[key] = {
                "m": m,
                "spec": spec,
                "from_trial": key in plan,
                "errors": errors,
                "stock_different": diff,
                **trials,
            }
            print(m, spec["kernel"], max(errors[1]), flush=True)
        save(
            args.tag,
            {
                "seed": args.seed,
                "reverse": args.reverse,
                "source": digest.hexdigest(),
                "reader": args.reader,
                "reader_digest": reader_id,
                "cases": results,
            },
        )


def compare(tag):
    import csv

    a, b = read(tag + "_a"), read(tag + "_b")
    assert a["seed"] != b["seed"] and not a["reverse"] and b["reverse"]
    assert all(a[k] == b[k] for k in ("reader", "source", "reader_digest"))
    with (ROOT / "read_down_isa.csv").open() as f:
        (ref,) = [v for v in csv.DictReader(f) if v["name"] == a["reader"]]
    assert ref["digest"] == a["reader_digest"]
    names = ("read", "repeat", "stock", "worker")
    out = []
    for m in range(1, 9):
        key = route(m)
        p, q = (r["cases"][key] for r in (a, b))
        assert (
            p["spec"] == q["spec"]
            and p["m"] == q["m"] == m
            and p["from_trial"] == q["from_trial"]
        )
        assert len(p["orders"]) == len(q["orders"]) == 24
        assert all(0 <= e < 0.006 for r in (p, q) for err in r["errors"] for e in err)
        t = [dict(zip(names, r["times"]["rotate"], strict=True)) for r in (p, q)]
        pair = [
            {
                "seed": meta["seed"],
                "order": [[names[i] for i in o] for o in r["orders"]],
            }
            for meta, r in ((a, p), (b, q))
        ]
        rec = {
            "m": m,
            "source": "trial" if p["from_trial"] else "installed",
            "method": p["spec"]["kernel"],
            "reader": a["reader"],
            "max_fp32": max(r["errors"][1][0] for r in (p, q)),
        }
        k = report(pair, rec, t, [("read", "read", "repeat"), ("stock", "stock")])
        ratios = [
            100 * median(s[basis]) / median(s["worker"])
            for s in t
            for basis in names[:2]
        ]
        k.update(
            weight_gbs=WEIGHT_BYTES / 1e3 / k["worker_us"],
            matched_pct=median(ratios),
            min_matched_pct=min(ratios),
            max_matched_pct=max(ratios),
        )
        out.append(k)
        print(
            m,
            *(
                round(k[field], 3)
                for field in (
                    "read_us",
                    "stock_us",
                    "worker_us",
                    "matched_pct",
                    "stock_min_saved_pct",
                )
            ),
        )
    records(tag + "_summary", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--plan")
    p.add_argument("--reader", default="flat_a")
    p.add_argument("--seed", type=int)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.plan:
        assert args.seed is not None
        run(args)
    else:
        compare(args.tag)
