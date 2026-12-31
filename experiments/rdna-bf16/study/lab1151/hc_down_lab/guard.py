"""Poison all output cells and change nonzero tail data between replays."""

import argparse
import signal

import torch

from . import asym_down, fold_down, strip_down
from .grid import PREFILL, read, records, route


def sample(pool):
    chosen = {}
    for s in pool:
        if s["kernel"] == "fold_down":
            key = (
                "fold",
                s["tail"],
                s["separate"],
                s["group_tile_n"],
                s["waves_n"],
                s["wave_rows"],
            )
        elif s["kernel"] == "asym_down":
            key = (
                "asym",
                s["group_tile_m"],
                s["group_tile_n"],
                s["waves_n"],
                s["remainder"],
                s["order"],
                s["schedule"],
            )
        elif s["kernel"] == "strip_down":
            key = ("strip", s["group_tile_n"], s["first"], s["waves_k"])
        else:
            continue
        chosen[key] = s
    assert chosen
    return chosen.values()


def check(spec, a, b, replay_only=False):
    mod = {"asym_down": asym_down, "fold_down": fold_down, "strip_down": strip_down}[
        spec["kernel"]
    ]
    cfg = mod.Config(**{k: v for k, v in spec.items() if k != "kernel"})
    mod.matmul(a, b, cfg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = mod.matmul(a, b, cfg)
    errors = []
    for _ in range(2):
        a.normal_()
        b.normal_()
        out.fill_(float("nan"))
        graph.replay()
        if replay_only:
            fresh = out.clone()
            out.fill_(float("nan"))
            graph.replay()
        else:
            fresh = mod.matmul(a, b, cfg)
        assert torch.equal(out, fresh), (spec, "graph")
        ref = a.float() @ b.float().T
        for sl in (slice(None), slice(256, 260), slice(260, None)):
            err = float((out[:, sl].float() - ref[:, sl]).norm() / ref[:, sl].norm())
            assert 0 <= err < 0.003, (spec, err)
            errors.append(err)
    return errors


@torch.inference_mode()
def main(args):
    torch.manual_seed(718633)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    grid = read(args.plan)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    rows = []
    for m in PREFILL:
        for i, s in enumerate(sample(grid[route(m)])):
            signal.alarm(35)
            with torch.cuda.stream(streams[i % 2]):
                a = torch.randn(m, 8192, dtype=torch.bfloat16, device="cuda")
                raw = a.new_full((272, 8256), float("nan"))
                b = raw[:, :8192].normal_()
                errs = check(s, a, b, args.replay_only)
                assert torch.isnan(raw[:, 8192:]).all()
                rows.append(
                    {
                        "m": m,
                        "stream": i % 2,
                        "kernel": s["kernel"],
                        "worst": max(errs),
                        "injection": max(errs[1::3]),
                        "padding": max(errs[2::3]),
                        "spec": repr(s),
                    }
                )
                print(m, i, s["kernel"], max(errs), flush=True)
    signal.alarm(0)
    records(args.tag, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--plan", default="prefill_grid")
    p.add_argument("--replay-only", action="store_true")
    main(p.parse_args())
