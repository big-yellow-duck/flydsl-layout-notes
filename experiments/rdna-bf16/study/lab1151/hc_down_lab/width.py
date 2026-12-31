"""Test the drop-in strip kernel on six actual HC-down widths."""

import argparse
import json
import os
import signal
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .grid import ROOT, outcomes, read, records, route, save

WIDTHS = (128, 256, 512, 1024, 1856, 2048)


def plan():
    # The M128 and M256 incumbents carry a production route. Wider
    # comparisons include stock and a competitive ordinary nomination.
    historical = outcomes(WIDTHS)
    incumbent = json.loads((ROOT.parent / "rdna_linear/routes.json").read_bytes())
    (spec,) = read("transfer256_pass")[route(256)]
    targets = {}
    source = []
    for m in WIDTHS:
        key = route(m)
        if m in (128, 256):
            current = incumbent[key]
            assert current["kernel"] == ("local_k" if m == 128 else "prefetch")
        else:
            score, packet, stock, trial, current = max(
                [
                    r
                    for r in historical[m]
                    if r[-1]["kernel"]
                    in ("pipeline", "prefetch", "panel", "fixed", "wmma_schedule")
                ],
                key=lambda r: r[0],
            )
            source.append(
                {
                    "m": m,
                    "packet": packet,
                    "stock_us": stock,
                    "trial_us": trial,
                    "saved_pct": score,
                    "spec": json.dumps(current, sort_keys=True),
                }
            )
        targets[key] = {"current": current, "candidate": spec}
        print(
            m,
            current["kernel"],
            current["group_tile_m"],
            current["group_tile_n"],
            current["stage_k"],
        )
    save("width_hold", targets)
    records("width_sources", source)


def inspect():
    import csv
    from contextlib import nullcontext
    from unittest.mock import patch

    import flydsl.compiler as flyc
    import torch

    from lab1151 import isa

    from . import strip_down as direct
    from .isa import coverage
    from .strip_package import strip_down

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    old = []
    for tag in ("strip_down", "strip_down_256"):
        with (ROOT / (tag + "_isa.csv")).open() as f:
            old.extend(csv.DictReader(f))
    rows = []
    prior = []
    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=isa.compile_one),
        torch.inference_mode(),
    ):
        for key, pair in read("width_hold").items():
            m = int(key.split("/")[1])
            spec = pair["candidate"]
            cfg = strip_down.StripDownConfig(
                **{k: v for k, v in spec.items() if k != "kernel"}
            )
            ref = direct.Config(**asdict(cfg))
            a = torch.empty((m, 8192), dtype=torch.bfloat16)
            b = torch.empty((272, 8256), dtype=a.dtype)[:, :8192]
            isa.calls.clear()
            with patch.object(
                strip_down, "projection_shape", return_value=(m, 272, 8192)
            ):
                out = strip_down.matmul_strip_down(a, b, cfg)
            assert out.shape == (m, 272) and out.dtype == a.dtype
            (binary,) = isa.calls
            assert binary["wavefront_size"] == 32 and not any(
                binary[k]
                for k in (
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                    "scratch",
                )
            )
            if m in (256, 512, 1024):
                (expected,) = [
                    r
                    for r in old
                    if int(r["m"]) == m and all(r[k] == str(v) for k, v in spec.items())
                ]
                assert all(str(v) == expected[k] for k, v in binary.items())
            rows.append({"m": m, **spec, **binary, **coverage(m, ref), "spills": 0})
            cur = pair["current"]
            for j, meta in enumerate(isa.measure(key, cur)):
                assert not any(
                    meta[k]
                    for k in (
                        "private_segment_fixed_size",
                        "sgpr_spill_count",
                        "vgpr_spill_count",
                        "scratch",
                    )
                )
                prior.append(
                    {
                        "key": key,
                        "spec": json.dumps(cur, sort_keys=True),
                        "part": j,
                        **meta,
                    }
                )
            print(m, binary["digest"][:16], binary["vgpr_count"], flush=True)
    records("width_strip_isa", rows)
    records("width_prior_isa", prior)


def run(args):
    import torch
    from checkpoint import loaded
    from vllm.config import VllmConfig, set_current_vllm_config

    from hc_gated import bench as harness
    from lab1151.rdna_linear import execute
    from lab1201.rdna_linear import local_k

    from . import bench, event_graph
    from .strip_package import strip_down

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    if args.profile:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(60)
    digest = sha256()
    for f in (
        __file__,
        bench.__file__,
        event_graph.__file__,
        execute.__file__,
        local_k.__file__,
        strip_down.__file__,
        harness.__file__,
        ROOT / (args.plan + ".json"),
    ):
        digest.update(Path(f).read_bytes())
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    table = read(args.plan)
    project = execute.reuse_launch(strip_down.matmul_strip_down)

    def capture(pairs, spec):
        if spec == "stock" or spec["kernel"] != "strip_down":
            return bench.capture(pairs, spec)
        cfg = strip_down.StripDownConfig(
            **{k: v for k, v in spec.items() if k != "kernel"}
        )
        project(*pairs[0], cfg)
        trial = torch.cuda.CUDAGraph()
        with torch.cuda.graph(trial, stream=torch.cuda.current_stream()):
            ys = [project(a, b, cfg) for a, b in pairs]
        return trial, ys

    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
        (ROOT / (args.tag + ".jsonl")).open("x") as fp,
    ):
        weights = loaded(155, "cuda")
        evict = torch.randn(32 << 20, device="cuda")
        keys = sorted(table, key=lambda k: int(k.split("/")[1]), reverse=args.reverse)
        for i, key in enumerate(keys):
            if args.profile:
                signal.alarm(60)
            m = int(key.split("/")[1])
            assert key == route(m)
            count = 1 if args.profile else 80
            pairs, gold = bench.inputs(m, weights, count)
            case = table[key]
            specs = ["stock", case["current"], case["current"], case["candidate"]]
            graphs = [capture(pairs, s) for s in specs]
            errors, diff = bench.check(pairs, graphs, gold)
            assert all(
                torch.equal(x, y)
                for x, y in zip(graphs[1][1], graphs[2][1], strict=True)
            )
            stats = (
                harness.profile(graphs, i)
                if args.profile
                else event_graph.trial(graphs, 24, args.seed + i, evict, count)
            )
            rec = {
                "m": m,
                "n": i,
                "key": key,
                "copies": count,
                "source": digest.hexdigest(),
                "seed": args.seed,
                "reverse": args.reverse,
                "specs": specs,
                "errors": errors,
                "stock_different": diff,
                **stats,
            }
            print(json.dumps(rec, separators=(",", ":")), file=fp, flush=True)
            print(m, count, diff, max(e[0] for e in errors), flush=True)
            del graphs, pairs, gold
    if args.profile:
        signal.alarm(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", nargs="?")
    p.add_argument("--plan", default="width_hold")
    p.add_argument("--seed", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if args.offline:
        inspect()
    elif args.tag:
        assert args.seed is not None
        run(args)
    else:
        plan()
