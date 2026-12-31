"""Compare launch tile orders, requiring every output bit to match its origin."""

import argparse
import json
import signal
from hashlib import sha256
from pathlib import Path

from .grid import ROOT, read
from .visit_plan import origin


def run(args):
    import torch
    from checkpoint import loaded
    from vllm.config import VllmConfig, set_current_vllm_config

    from hc_gated import bench as harness
    from lab1151.rdna_linear import execute
    from lab1201.rdna_linear import local_k

    from . import bench, event_graph, visit_strip
    from .strip_package import strip_down

    def capture(pairs, spec):
        if spec == "stock" or spec["kernel"] not in ("strip_down", "visit_strip"):
            return bench.capture(pairs, spec)
        if spec["kernel"] == "visit_strip":
            typ, fn = visit_strip.VisitConfig, visit_strip.matmul_visit
        else:
            typ, fn = strip_down.StripDownConfig, strip_down.matmul_strip_down
        invoke = execute.reuse_launch(fn)
        cfg = typ(**{k: v for k, v in spec.items() if k != "kernel"})
        invoke(*pairs[0], cfg)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = [invoke(a, b, cfg) for a, b in pairs]
        return graph, outputs

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    plan = "visit_hold" if args.hold else "visit_grid"
    cases = read(plan)
    assert cases
    digest = sha256()
    for f in (
        __file__,
        bench.__file__,
        harness.__file__,
        visit_strip.__file__,
        strip_down.__file__,
        execute.__file__,
        local_k.__file__,
        event_graph.__file__,
        ROOT / (plan + ".json"),
    ):
        digest.update(Path(f).read_bytes())
    if args.profile:
        assert args.hold
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(60)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
        (ROOT / (args.tag + ".jsonl")).open("x") as fp,
    ):
        weights = loaded(155, "cuda")
        evict = torch.randn(32 << 20, device="cuda")
        count = 1 if args.profile else 80
        for n, key in enumerate(sorted(cases, reverse=args.reverse)):
            entry = cases[key]
            m = int(key.split("/")[1])
            pairs, gold = bench.inputs(m, weights, count)
            if args.hold:
                specs = [
                    "stock",
                    entry["current"],
                    entry["current"],
                    entry["candidate"],
                ]
            else:
                specs = [
                    "stock",
                    "stock",
                    entry["current"],
                    *entry["origins"],
                    *entry["choices"],
                ]
            graphs = [capture(pairs, s) for s in specs]
            errors, changed = bench.check(pairs, graphs, gold)
            i = int(args.hold)
            assert all(
                torch.equal(x, y)
                for x, y in zip(graphs[i][1], graphs[i + 1][1], strict=True)
            )
            exact = 0
            for j, s in enumerate(specs):
                if s == "stock" or s["kernel"] != "visit_strip":
                    continue
                ref = origin(s)
                if ref in specs:
                    values = graphs[specs.index(ref)][1]
                else:
                    extra, values = capture(pairs, ref)
                    extra.replay()
                for prior, worker in zip(values, graphs[j][1], strict=True):
                    assert torch.equal(
                        prior.view(torch.int16), worker.view(torch.int16)
                    ), (m, s)
                    exact += 1
            stats = (
                harness.profile(graphs, n)
                if args.profile
                else event_graph.trial(
                    graphs, 24 if args.hold else 12, args.seed + n, evict, count
                )
            )
            result = {
                "key": key,
                "m": m,
                "n": n,
                "source": digest.hexdigest(),
                "copies": count,
                "reverse": args.reverse,
                "seed": args.seed,
                "errors": errors,
                "stock_different": changed,
                "specs": specs,
                "bitwise": exact,
                **stats,
            }
            print(json.dumps(result, separators=(",", ":")), file=fp, flush=True)
            print(m, len(specs), exact, max(e[0] for e in errors), flush=True)
            del graphs
    signal.alarm(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hold", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--profile", action="store_true")
    run(p.parse_args())
