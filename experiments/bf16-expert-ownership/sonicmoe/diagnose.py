"""Trace differences between vLLM-style and SonicMoE-style BF16 rounding."""

import argparse
import contextlib
import json
import runpy
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compare_expert_ownership as bench
import compare_sonicmoe as sonic


def trace(cpu, token, channel):
    """Recompute this output with FP64 dots and explicit BF16 boundaries."""
    x, gate_up, down, scores, ids = cpu
    gate = []
    up = []
    columns = []
    for expert in ids[token].tolist():
        pair = gate_up[expert].double() @ x[token].double()
        g, u = pair.bfloat16().float().chunk(2)
        gate.append(g)
        up.append(u)
        columns.append(down[expert, channel].double())
    silu = torch.nn.functional.silu(torch.stack(gate))
    results = {}
    for activation in ("round_silu", "fp32_silu"):
        a = silu.bfloat16().float() if activation == "round_silu" else silu
        intermediate = (a * torch.stack(up)).bfloat16()
        y = (intermediate.double() * torch.stack(columns)).sum(dim=1).float()
        for weighting in ("weight_first", "round_down_first"):
            if weighting == "weight_first":
                values = (y * scores[token]).bfloat16().float()
            else:
                values = y.bfloat16().float() * scores[token]
            results[f"{activation}/{weighting}"] = {
                "by_slot": values.tolist(),
                "sum": values.sum().item(),
                "output": values.sum().bfloat16().item(),
            }
    return {
        "ids": ids[token].tolist(),
        "scores": scores[token].tolist(),
        "arithmetic": results,
    }


def replay(launch):
    stream = torch.cuda.current_stream()
    launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = launch()
    y.fill_(float("nan"))
    graph.replay()
    return y.cpu()


def check(label, sm, original, matched):
    shape, cpu = bench.inputs(label)
    gpu = tuple(v.cuda() for v in cpu)

    def flydsl(modules):
        selected = bench.select(modules, shape, "dispatch")
        _, launch = next(bench.calls(selected, shape, gpu, {}))
        return replay(launch)

    baseline = replay(sonic.sonic_call(sm, gpu)[0])
    fly = flydsl(original)
    control = flydsl(matched)
    torch_fly = bench.BENCH["fixed_route_reference"](*cpu)
    torch_sonic = sonic.sonic_reference(*cpu)
    errors = {
        "sonic": bench.check(baseline, torch_sonic),
        "original": bench.check(fly, torch_fly),
        "matched": bench.check(control, torch_sonic),
    }

    def outside(lhs, rhs):
        return ~torch.isclose(lhs.float(), rhs.float(), atol=0.008, rtol=0.018)

    bad = outside(fly, baseline)
    remaining = outside(control, baseline)
    rows = []
    for token, channel in (bad | remaining).nonzero().tolist()[:16]:
        row = {"token": token, "channel": channel}
        for name, tensor in (
            ("original", fly),
            ("torch_original", torch_fly),
            ("matched", control),
            ("sonic", baseline),
            ("torch_sonic", torch_sonic),
        ):
            row[name] = tensor[token, channel].item()
        rows.append({**row, **trace(cpu, token, channel)})
    return {
        "elements": fly.numel(),
        "max_abs_error": errors,
        "outside_original": bad.sum().item(),
        "outside_matched": remaining.sum().item(),
        "first_differences": rows,
    }


def main(labels):
    from aiter.ops.triton.moe import sonicmoe as sm

    torch.set_num_threads(4)
    paths = bench.lesson_paths(argparse.Namespace(track="dispatch", candidate=None))

    def load(paths):
        return {p.parent.name: runpy.run_path(str(p)) for p in paths}

    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        original = load(paths)
        matched = load(sonic.match_rounding(paths, Path(tmp)))
        return {name: check(name, sm, original, matched) for name in labels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["q1023"])
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        results = main(args.cases)
    print(json.dumps(results, indent=2))
