"""Check changing inputs, skew, invalid routes and caller-owned buffers in graphs."""

import argparse
import contextlib
import csv
import inspect
import runpy
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_expert_ownership as bench
import compare_sonicmoe as sonic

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
    invalid[::3, 1 % ids.size(1)] = experts
    invalid[::7, :] = torch.iinfo(torch.int32).max
    invalid[::5, 2 % ids.size(1)] = torch.iinfo(torch.int32).min
    return (
        ids,
        torch.zeros_like(ids),
        torch.full_like(ids, -1),
        random,
        torch.full_like(ids, experts - 1),
        invalid,
        ids,
    )


def check_tile_owners(workspace, ids, experts, block_m, fuse_rows):
    """The fused path must leave its global activation rows untouched."""
    counts = torch.bincount(ids[(ids >= 0) & (ids < experts)], minlength=experts)
    start = 0
    expected = []
    unused = []
    for expert, count in enumerate(counts.tolist()):
        for offset in range(0, count, block_m):
            rows = min(count - offset, block_m)
            expected.append([expert, start, rows])
            unused.extend([rows <= fuse_rows] * rows)
            start += rows
    tiles = workspace["tiles"]
    counts = workspace["tile_count"].tolist()
    if "grouped" in workspace:
        # Grouped projections see only the indices of the large tiles.
        chosen = [i for i, tile in enumerate(expected) if tile[2] > fuse_rows]
        assert counts == [len(expected), start, len(chosen)]
        assert tiles[: len(expected), :3].tolist() == expected
        table = workspace["grouped"]
        assert len(chosen) <= ids.numel() // (fuse_rows + 1)
        if table.ndim == 1:
            assert table[: len(chosen)].tolist() == chosen
        else:
            assert table[: len(chosen), :3].tolist() == [expected[i] for i in chosen]
        assert (table[len(chosen) :] == -7).all()
    elif len(counts) == 3:
        grouped = [t for t in expected if t[2] > fuse_rows]
        fused = [t for t in expected if t[2] <= fuse_rows]
        assert counts == [len(grouped), start, len(fused)]
        assert tiles[: len(grouped), :3].tolist() == grouped
        assert tiles[len(tiles) - len(fused) :, :3].tolist() == fused[::-1]
        assert len(grouped) <= ids.numel() // (fuse_rows + 1)
        assert len(grouped) + len(fused) <= len(tiles)
        # The two launches must leave the gap between the lists untouched.
        gap = tiles[len(grouped) : len(tiles) - len(fused)]
        assert (gap == -7).all()
    else:
        assert counts == [len(expected), start]
        assert tiles[: len(expected), :3].tolist() == expected
    routes = workspace["sorted_ids"][:start].long().cpu()
    valid = (ids >= 0) & (ids < experts)
    assert torch.equal(routes.sort().values, valid.flatten().nonzero().flatten())
    # The scatter may choose any order within an expert.
    assert torch.equal(ids.flatten()[routes], ids[valid].sort().values)
    scratch = workspace["activated"][:start].isnan().cpu()
    mask = torch.tensor(unused, dtype=torch.bool)
    assert scratch[mask].all() and not scratch[~mask].any()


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
        if "FUSE_ROWS" in module:
            check_tile_owners(workspace, ids, experts, tile[0], module["FUSE_ROWS"])
    return len(cases)


def main(extra):
    torch.set_num_threads(4)
    torch.manual_seed(841)
    paths = [
        *sorted(bench.OWNERSHIP.glob("0[5-9]-*/solution.py")),
        *sorted(bench.PREFILL.glob("*/solution.py")),
        *sorted(bench.PREFILL.glob("medium/*/solution.py")),
        *extra,
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in paths:
            module = runpy.run_path(str(path))
            if "_default_config" in module:
                tests = PREFILL
                if "FUSE_ROWS" in module:
                    # Balanced routing gives two 17-row and two 16-row tiles.
                    tests += (
                        ((33, 256, 4, 64, 2), (64, 32, 128, 4)),
                        # All tiles have 17 rows, reaching the grouped bound.
                        ((34, 256, 4, 64, 2), (64, 32, 128, 4)),
                        # Even a full 16-row tile uses the fused path here.
                        ((37, 128, 4, 64, 2), (16, 32, 32, 1)),
                    )
                count = sum(check(module, shape, tile) for shape, tile in tests)
            else:
                tests = SHORT
                count = sum(check(module, shape) for shape in SHORT)
            print(
                f"{path.parent.name} passed {count} replays and {3 * len(tests)} buffer checks",
                flush=True,
            )


def model_replays(tokens, paths, sm=None):
    """Capture each backend once, then change the live route distribution."""
    shape, cpu = bench.inputs(f"q{tokens}")
    _, _, experts, _, top_k = shape
    modules = {p.parent.name: runpy.run_path(str(p)) for p in paths}
    selected = bench.select(modules, shape, "dispatch")
    (name,) = selected
    gpu = tuple(t.cuda() for t in cpu)
    schedules = {}
    fly = dict(bench.calls(selected, shape, gpu, schedules))[name]
    if sm is None:
        baseline = bench.triton_experts_call(shape, gpu)
        reference = bench.BENCH["fixed_route_reference"]
    else:
        baseline, counts = sonic.sonic_call(sm, gpu)
        reference = sonic.sonic_reference
    stream = torch.cuda.current_stream()
    captures = []
    for launch in (fly, baseline):
        launch()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = launch()
        captures.append((graph, output))

    row = torch.arange(tokens)[:, None]
    slot = torch.arange(top_k)[None, :]
    perm = torch.randperm(experts, generator=torch.Generator().manual_seed(15))
    skew = (row * (row % 5 == 0) + slot) % experts
    scores = torch.rand(tokens, experts, generator=torch.Generator().manual_seed(29))
    ids = cpu[-1]
    results = []
    patterns = [
        ("balanced", ids),
        ("skewed", perm[skew].int()),
        ("hot", ids[:1].expand_as(ids)),
        ("random", perm[scores.topk(top_k, dim=1).indices].int()),
    ]
    if sm is not None:
        public, histogram, public_scores, public_ids = sonic.public_layer(sm, gpu)
        patterns.append(("router", public_ids.cpu()))
    patterns.append(("restored", ids))
    for pattern, current in patterns:
        # All top-k slots contain distinct valid IDs, including the hot case.
        x = -cpu[0] if pattern == "hot" else cpu[0]
        weights = cpu[-2].flip(1) if pattern == "hot" else cpu[-2]
        if pattern == "router":
            weights = public_scores.cpu()
        expected = reference(x, cpu[1], cpu[2], weights, current).cuda()
        gpu[0].copy_(x)
        gpu[-2].copy_(weights)
        gpu[-1].copy_(current)
        workspace = fly.keywords["workspace"]
        for buf in workspace.values():
            buf.fill_(float("nan") if buf.is_floating_point() else -7)
        errors = []
        for graph, output in captures:
            output.fill_(float("nan"))
            graph.replay()
            errors.append(bench.check(output, expected))
        if "FUSE_ROWS" in selected[name]:
            check_tile_owners(
                workspace,
                current,
                experts,
                schedules[name]["block_m"],
                selected[name]["FUSE_ROWS"],
            )
        if sm is not None:
            observed = current.flatten().bincount(minlength=experts).int()
            torch.testing.assert_close(counts.cpu(), observed, atol=0, rtol=0)
            bench.check(captures[0][1], captures[1][1])
            if pattern == "router":
                torch.testing.assert_close(counts, histogram, atol=0, rtol=0)
                torch.testing.assert_close(captures[1][1], public, atol=0, rtol=0)
        different = (captures[0][1] != captures[1][1]).sum().item()
        results.append(
            [
                tokens,
                pattern,
                name,
                current.unique().numel(),
                *errors,
                different,
                expected.numel(),
            ]
        )
    return results


def check_model(sizes, sm=None):
    torch.set_num_threads(4)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "tokens",
            "routing",
            "lesson",
            "experts",
            "fly_max_abs_error",
            "triton_max_abs_error" if sm is None else "sonic_max_abs_error",
            "different_elements",
            "elements",
        ]
    )
    paths = bench.lesson_paths(argparse.Namespace(track="dispatch", candidate=None))
    with torch.cuda.stream(torch.cuda.Stream()), tempfile.TemporaryDirectory() as tmp:
        if sm is not None:
            paths = sonic.match_rounding(paths, Path(tmp))
        for tokens in sizes:
            with contextlib.redirect_stdout(sys.stderr):
                rows = model_replays(tokens, paths, sm)
            writer.writerows(rows)
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "extra", nargs="*", type=Path, help="Additional candidate solution.py paths"
    )
    parser.add_argument(
        "--qwen",
        type=int,
        nargs="+",
        help="Replay selected lengths with TritonExperts.apply",
    )
    parser.add_argument(
        "--sonic",
        action="store_true",
        help="Use SonicMoE and scratch copies with matching BF16 rounding for --qwen",
    )
    args = parser.parse_args()
    if args.sonic and not args.qwen:
        parser.error("--sonic requires --qwen")
    if args.qwen:
        if args.extra or min(args.qwen) < 1:
            parser.error(
                "--qwen takes positive token counts and uses the dispatch track"
            )
        if args.sonic:
            with contextlib.redirect_stdout(sys.stderr):
                from aiter.ops.triton.moe import sonicmoe
            check_model(args.qwen, sonicmoe)
        else:
            check_model(args.qwen)
    else:
        main(args.extra)
