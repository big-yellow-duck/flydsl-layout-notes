"""Check changing inputs, skew, invalid routes and caller-owned buffers in graphs."""

import argparse
import inspect
import runpy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_expert_ownership as bench

SHORT = ((1, 128, 128, 64, 8), (73, 128, 128, 64, 8), (69, 97, 9, 65, 4))
PREFILL = (
    ((97, 256, 8, 128, 4), (64, 32, 128, 4)),
    ((161, 128, 8, 64, 4), (128, 64, 64, 4)),
    ((71, 127, 7, 65, 4), (64, 32, 32, 2)),
)


def shifted(tensor):
    """Return a contiguous view with a base shifted by one element."""
    storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="cuda")
    return storage[1:].view_as(tensor).copy_(tensor)


def assignments(ids, experts):
    random = torch.randn(ids.size(0), experts).topk(ids.size(1), dim=1).indices.int()
    invalid = random.clone()
    invalid[::2, 0] = -1
    invalid[::3, 1] = experts
    invalid[::7, :] = torch.iinfo(torch.int32).max
    invalid[::5, 2] = torch.iinfo(torch.int32).min
    return (
        ids,
        torch.zeros_like(ids),
        torch.full_like(ids, -1),
        random,
        torch.full_like(ids, experts - 1),
        invalid,
        ids,
    )


def check(module, shape, tile=None):
    launch = module["moe_bf16"]
    cpu = bench.BENCH["make_fixed_route_inputs"](*shape, seed=73)
    gpu = tuple(shifted(t) for t in cpu)
    storage = torch.full(
        (gpu[0].numel() + 32,), float("nan"), dtype=gpu[0].dtype, device="cuda"
    )
    out = storage[1 : 1 + gpu[0].numel()].view_as(gpu[0])
    kwargs = {}
    if "workers" in inspect.signature(launch).parameters:
        kwargs["workers"] = 4
    if tile:
        m, n, k, waves = tile
        kwargs["config"] = module["Config"](m, n, k, row_waves=waves)
        spec = module["_workspace_spec"](shape, m)
    else:
        spec = module["_workspace_spec"](shape)
    workspace = {
        key: shifted(torch.empty(dims, dtype=dtype, device="cuda"))
        for key, dims, dtype in spec
    }
    for bad in (
        {"out": gpu[0]},
        {"out": out, "workspace": {"contributions": out}},
        {"out": out.float()},
    ):
        try:
            launch(*gpu, **kwargs, **bad)
        except (ValueError, TypeError):
            continue
        raise AssertionError("An invalid output or workspace was accepted")
    kwargs.update(out=out, workspace=workspace)
    assert launch(*gpu, **kwargs) is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = launch(*gpu, **kwargs)
    assert result is out
    experts = shape[2]
    cases = assignments(cpu[-1], experts)
    for index, ids in enumerate(cases):
        # Reuse all addresses and vary the hidden states, coefficients and IDs.
        x = (cpu[0].float() * (1 + index / 12)).bfloat16()
        scales = cpu[-2].roll(index, 1).clone()
        valid = (ids >= 0) & (ids < experts)
        scales[~valid] = float("nan")
        expected = bench.BENCH["fixed_route_reference"](x, cpu[1], cpu[2], scales, ids)
        gpu[0].copy_(x)
        gpu[-2].copy_(scales)
        gpu[-1].copy_(ids)
        # Every replay must rebuild its live state, including the empty worklist.
        for buf in workspace.values():
            buf.fill_(float("nan") if buf.is_floating_point() else -7)
        out.fill_(float("nan"))
        graph.replay()
        bench.check(result.cpu(), expected)
        assert (
            storage[0].isnan().item()
            and storage[1 + out.numel() :].isnan().all().item()
        )
        if tile:
            assert workspace["tile_count"][1].item() == valid.sum().item()
    return len(cases)


def main(extra):
    torch.set_num_threads(4)
    torch.manual_seed(841)
    paths = [
        *sorted(bench.OWNERSHIP.glob("0[5-9]-*/solution.py")),
        *sorted(bench.PREFILL.glob("*/solution.py")),
        *extra,
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in paths:
            module = runpy.run_path(str(path))
            if "_default_config" in module:
                count = sum(check(module, shape, tile) for shape, tile in PREFILL)
            else:
                count = sum(check(module, shape) for shape in SHORT)
            print(
                f"{path.parent.name} passed {count} replays and nine buffer checks",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "extra", nargs="*", type=Path, help="Additional candidate solution.py paths"
    )
    main(parser.parse_args().extra)
