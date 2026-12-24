"""Run from the vLLM worktree in its ROCm environment."""

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.append(str(HERE.parent / "nvfp4-moe-workgroups"))

import bench
import torch
from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4 import launch


@torch.inference_mode()
def inputs(model, m, seed_offset=0, routing=None):
    h, i, e, k = bench.SHAPES[model]
    seed = 3682 + list(bench.SHAPES).index(model) * 10000 + m + seed_offset
    kw = {
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "device": "cuda",
    }

    def projection(n, width):
        return (
            torch.randint(256, (e, n, width // 2), dtype=torch.uint8, **kw),
            torch.randint(32, 57, (e, n, width // 16), dtype=torch.uint8, **kw),
            (0.27 + 0.17 * torch.rand(e, **kw)) / width**0.5,
        )

    w1, s1, g1 = projection(2 * i, h)
    w2, s2, g2 = projection(h, i)
    x = torch.randn(m, h, dtype=torch.bfloat16, **kw)
    # Break ties at the cutoff consistently across independent profiler passes.
    scores = torch.rand(m, e, **kw)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()
    wt, ids = scores.gather(1, ids).softmax(1), ids.int()
    if routing is not None:
        wt, ids = routing
        assert wt.shape == ids.shape == (m, k)
    counts = torch.bincount(ids.cpu().flatten(), minlength=e).tolist()
    active = sum(bool(n) for n in counts)
    copies = math.ceil((64 * 2**20) / (active * 3 * h * i * 9 // 16))
    weights = (w1, w2, s1, s2, g1, g2)
    banks = [weights] + [tuple(w.clone() for w in weights) for _ in range(copies - 1)]
    act = {}
    if model == "Inkling":
        act = {
            "activation": launch.MoEActivation.SITU,
            "situ_beta": 7.0,
            "situ_linear_beta": 7.0,
        }
    if model == "Gemma4":
        act = {"activation": launch.MoEActivation.GELU_TANH}

    return x, banks, wt, ids, act, counts, seed


@torch.inference_mode()
def measure(model, m):
    h, i, e, k = bench.SHAPES[model]
    x, banks, wt, ids, act, counts, seed = inputs(model, m)
    copies = len(banks)
    plan = launch.workspace_plan(m, k, e, h, i)
    buffers = [x.new_empty(shape) for shape in plan.shapes]
    out = torch.empty_like(x)

    def run():
        for bank in banks:
            launch.moe_nvfp4(x, *bank, wt, ids, out, *buffers, **act)

    graph = bench.capture(run)
    graph.replay()
    assert torch.isfinite(out).all().item()
    samples = bench.measure({"layer": (graph,)}, 21)["layer"]
    return {
        "model": model,
        "m": m,
        "shape": [h, i, e, k],
        "seed": seed,
        "counts": counts,
        "schedule": plan.schedule.name,
        "copies": copies,
        "us": [s / copies for s in samples],
    }


if __name__ == "__main__":
    from reference import baseline

    launch = baseline()
    source = Path(launch.__file__).parent
    metadata = dict(
        bench.metadata(),
        files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.glob("*.py"))
        },
    )
    path = HERE / "samples.jsonl"
    done = set()
    if path.exists():
        lines = path.read_text().splitlines()
        assert json.loads(lines[0]) == metadata
        done = {(c["model"], c["m"]) for c in map(json.loads, lines[1:])}
    else:
        path.write_text(json.dumps(metadata) + "\n")
    for model in bench.SHAPES:
        for power in range(14):
            m = 2**power
            if (model, m) in done:
                continue
            case = measure(model, m)
            with path.open("a") as f:
                print(json.dumps(case), file=f)
            print(model, m, case["schedule"], sorted(case["us"])[10], flush=True)
