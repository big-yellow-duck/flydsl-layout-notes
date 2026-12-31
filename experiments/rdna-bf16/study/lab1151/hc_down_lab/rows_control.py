"""Exercise partial M tiles with bounded stores and changed, unpadded data."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from lab1151.rdna_linear.execute import reuse_launch

from . import bench
from .grid import read
from .strip_package import partial


def parameters(spec):
    return partial.StripDownConfig(**{k: v for k, v in spec.items() if k != "kernel"})


def guard(m, spec):
    cfg = parameters(spec)
    bm = cfg.group_tile_m
    data = torch.full((m + bm, 8192), float("nan"), device="cuda", dtype=torch.bfloat16)
    a = data[:m]
    b = data.new_full((272, 8256), float("nan"))[:, :8192]
    backing = data.new_full((m + 2 * bm, 272), -13.5)
    c = backing[bm : bm + m]
    constants = partial._parameters(m, cfg)

    def launch():
        partial.execute(
            partial._launch,
            (a, b, c),
            constants,
            partial.fx.Stream(torch.cuda.current_stream()),
            16,
            cfg.stage_k,
            config=cfg,
            specialize=2,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        launch()
    checks = []
    for _ in range(2):
        a.normal_()
        b.normal_()
        c.fill_(float("nan"))
        graph.replay()
        first = c.clone()
        c.fill_(float("nan"))
        graph.replay()
        assert torch.equal(first.view(torch.int16), c.view(torch.int16))
        assert torch.all(backing[:bm] == -13.5) and torch.all(
            backing[bm + m :] == -13.5
        )
        ref = a.float() @ b.float().T
        for segment in (slice(0, 256), slice(256, 260), slice(260, None)):
            err = float(
                (first[:, segment].float() - ref[:, segment]).norm()
                / ref[:, segment].norm()
            )
            assert 0 <= err < 0.003, (m, spec, err)
            checks.append(err)
    return max(checks)


@torch.inference_mode()
def run(args):
    table = read(args.plan)
    torch.manual_seed(args.seed)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        Path(args.tag + ".guard.jsonl").open("x") as f,
    ):
        for key, specs in table.items():
            for spec in specs:
                if spec["kernel"] == "strip_down":
                    err = guard(int(key.split("/")[1]), spec)
                    print(
                        json.dumps({"key": key, "spec": spec, "max_rel": err}),
                        file=f,
                        flush=True,
                    )
    base = bench.select

    def resolve(spec):
        if spec == "stock" or spec["kernel"] != "strip_down":
            return base(spec)
        fn = reuse_launch(partial.matmul_strip_down)
        cfg = parameters(spec)
        return lambda a, b: fn(a, b, cfg)

    with patch.object(bench, "select", resolve):
        bench.run(args)
