"""Compare individual contributions with prefill 05 across graph replays."""

import argparse
import runpy
from functools import partial
from pathlib import Path

import torch
from check_replays import assignments, bench

# T, H, E, I, top-k, M, N, K, row waves, scratch offset in BF16 elements.
TESTS = (
    (161, 128, 8, 64, 4, 128, 64, 64, 4, 0),
    (161, 128, 8, 64, 4, 128, 64, 64, 4, 1),
    (97, 256, 8, 128, 4, 64, 32, 128, 4, 2),
    (97, 80, 8, 65, 4, 64, 32, 32, 2, 4),
    (65, 272, 4, 32, 2, 128, 128, 32, 4, 0),
    (71, 127, 7, 65, 4, 64, 32, 32, 2, 1),
)


def capture(module, gpu, shape, tile, offset):
    m, n, k, waves = tile
    config = module["Config"](m, n, k, row_waves=waves)
    workspace = {
        name: torch.empty(dims, device="cuda", dtype=dtype)
        for name, dims, dtype in module["_workspace_spec"](shape, m)
    }
    slots = workspace["contributions"]
    start = 8 + offset
    guard = torch.full(
        (slots.numel() + 24,), torch.nan, device="cuda", dtype=slots.dtype
    )
    slots = guard[start : start + slots.numel()].view_as(slots)
    workspace["contributions"] = slots
    out = torch.empty_like(gpu[0])
    launch = partial(
        module["moe_bf16"], *gpu, out=out, workspace=workspace, config=config
    )
    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        launch()
    # Keep all addresses, including scratch, alive throughout every replay.
    return graph, out, workspace, guard


def check(original, packed, test):
    shape, tile, offset = test[:5], test[5:9], test[9]
    tokens, hidden, experts, _, top_k = shape
    cpu = bench.BENCH["make_fixed_route_inputs"](*shape, seed=73)
    gpu = tuple(t.cuda() for t in cpu)
    captures = [capture(m, gpu, shape, tile, offset) for m in (original, packed)]
    arch = torch.cuda.get_device_properties(0).gcnArchName
    inputs = assignments(cpu[-1], experts)
    for index, ids in enumerate(inputs):
        valid = (ids >= 0) & (ids < experts)
        scales = cpu[-2].roll(index, 1).clone()
        scales[~valid] = torch.nan
        gpu[-1].copy_(ids)
        gpu[-2].copy_(scales)
        expected = bench.BENCH["fixed_route_reference"](*cpu[:3], scales, ids)
        contributions = []
        for graph, out, workspace, guard in captures:
            for buf in workspace.values():
                buf.fill_(torch.nan if buf.is_floating_point() else -7)
            out.fill_(torch.nan)
            graph.replay()
            bench.check(out.cpu(), expected)
            start = 8 + offset
            assert guard[:start].isnan().all()
            assert guard[start + tokens * top_k * hidden :].isnan().all()
            slots = workspace["contributions"].cpu()
            assert slots[~valid.flatten()].isnan().all()
            contributions.append(slots[valid.flatten()])
        target, actual = contributions
        if hidden % 16 == 0 and arch.startswith("gfx11") and target.numel():
            # Split the group into two rows, then interleave the parities.
            actual = actual.reshape(-1, 2, 8).transpose(1, 2).reshape_as(target)
        torch.testing.assert_close(actual, target, atol=0, rtol=0)
        assert torch.equal(captures[0][1], captures[1][1])
    return len(inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(143)
    baseline = runpy.run_path(str(bench.PREFILL / "05-valid-routes/solution.py"))
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in args.candidate:
            variant = runpy.run_path(str(path))
            total = sum(check(baseline, variant, case) for case in TESTS)
            print(
                path.parent.name,
                total,
                "bitwise scratch and output comparisons",
                flush=True,
            )
