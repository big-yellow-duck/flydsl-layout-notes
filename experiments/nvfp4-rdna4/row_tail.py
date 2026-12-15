"""Compare the default 8192+4 WMMA split with single-grid alternatives on gfx1201."""

import argparse
import contextlib
import csv
import ctypes as ct
import io
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from reproduce import REPO, ROOT, SOURCE, original_wmma


def graph_node_types(graph):
    """Read the HIP graph nodes before replay. Kernel = 0 and memset = 2."""
    import torch

    hip = ct.CDLL(torch._C.__file__)
    handle = ct.c_void_p(graph.raw_cuda_graph())
    count = ct.c_size_t()
    if hip.hipGraphGetNodes(handle, None, ct.byref(count)):
        raise RuntimeError("HIP graph node count failed")
    nodes = (ct.c_void_p * count.value)()
    if hip.hipGraphGetNodes(handle, nodes, ct.byref(count)):
        raise RuntimeError("HIP graph enumeration failed")
    types = []
    for node in nodes:
        kind = ct.c_int()
        if hip.hipGraphNodeGetType(ct.c_void_p(node), ct.byref(kind)):
            raise RuntimeError("HIP graph node type failed")
        types.append(kind.value)
    return types


def candidates(kernel, n, k):
    base = kernel.PRESETS[8192, n, k]
    yield "same_tile", base
    for traversal in (1, 2, 4, 8, 16):
        c = replace(base, traversal_group_m=traversal)
        if c != base:
            yield f"group{traversal}", c
    yield "swizzle", replace(base, b_lds_mode="padding_swizzle")
    yield "unroll2", replace(base, k_unroll=2)
    yield (
        "k32_two",
        replace(base, stage_k=32, k_unroll=2, paired_weight_loads=False, lds_buffers=2),
    )
    yield "tile64", replace(base, group_tile_m=64)
    yield "tile256", replace(base, group_tile_m=256, waves_per_group_m=4)


def check_launches(kernel):
    """Exercise the default selector on partial tiles and replay split-K scratch."""
    import torch

    split = kernel.NvFp4GemmConfig(group_tile_n=32, waves_per_group_n=1, split_k=2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for m, n, k, config, launches in (
            (260, 12288, 17408, None, 2),
            (1028, 12288, 17408, None, 2),
            (2052, 12288, 17408, None, 2),
            (8192, 5120, 17408, None, 1),
            (8192, 17408, 5120, None, 1),
            (8196, 5120, 17408, None, 2),
            (8196, 17408, 5120, None, 2),
            (8196, 5120, 17408, kernel.SINGLE_LAUNCH_PRESETS[8196, 5120, 17408], 1),
            (8196, 17408, 5120, kernel.SINGLE_LAUNCH_PRESETS[8196, 17408, 5120], 1),
            (17, 97, 272, split, 1),
        ):
            if m == 8196 and config is None:
                chosen = kernel.default_config(m, n, k, torch.device("cuda"))
                assert chosen == kernel.NvFp4RowSplitConfig(
                    8192, kernel.PRESETS[8192, n, k], kernel.PRESETS[16, n, k]
                )
            # Each weight nibble and its FP8 scale both decode to one.
            a = torch.ones(m, k, device="cuda").to(torch.float8_e4m3fn)
            packed = torch.full((n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
            scales = torch.full((n, k // 16), 56, device="cuda", dtype=torch.uint8)
            weights = kernel.repack_nvfp4_weights(
                packed, scales, torch.tensor([1.0], device="cuda")
            )
            guard = torch.empty(m + 2, n, device="cuda", dtype=torch.bfloat16)
            launch = partial(
                kernel.matmul_nvfp4_repacked, a, weights, config=config, out=guard[1:-1]
            )
            launch()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                launch()
            types = graph_node_types(graph)
            assert types.count(0) == launches, (m, n, k, types)
            if config is split:
                assert types.count(2) == 1, types
            graph.instantiate()
            for _ in range(4):
                guard.fill_(-1)
                graph.replay()
                assert (guard[1:-1] == k).all() and (guard[[0, -1]] == -1).all()
            print(m, n, k, "kernel count", launches, "four valid replays", flush=True)


def run(folder, check_only):
    (folder / "solution.py").write_text(original_wmma())
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    sys.path.insert(0, str(folder))
    dump = folder / "dump"
    dump.mkdir()
    if not check_only:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
        )
    import solution
    import torch
    from screen import measure
    from tune import fixture, resources

    torch.set_num_threads(4)
    if check_only:
        return check_launches(solution)

    def audit(a, w, out, cfg):
        for file in dump.rglob("*final_isa.s"):
            file.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            solution.matmul_nvfp4_repacked(a, w, out=out, config=cfg)
        return resources(dump)

    def capture(fn):
        fn()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            fn()
        count = graph_node_types(graph).count(0)
        graph.instantiate()
        return graph, count

    def dispatch(a, w, raw, out, cfg, repack):
        weights = solution.repack_nvfp4_weights(*raw) if repack else w
        solution.matmul_nvfp4_repacked(a, weights, out=out, config=cfg)

    m = 8196
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / "results/row_tail.csv").open("w") as f,
    ):
        writer = None
        for n, k in ((5120, 17408), (17408, 5120)):
            configs = dict(candidates(solution, n, k))
            tail = solution.PRESETS[16, n, k]
            meta = {}
            for seed in (409, 19, 277, 673):
                (a, w, raw), out, (rr, cc, ref) = fixture(m, n, k, seed)
                if not meta:
                    for name, cfg in [("tail", tail), *configs.items()]:
                        meta[name] = audit(a, w, out, cfg)
                        print(n, name, meta[name], flush=True)
                    valid = {
                        name
                        for name, r in meta.items()
                        if not any(
                            r[key]
                            for key in (
                                "vgpr_spill_count",
                                "sgpr_spill_count",
                                "private_segment_fixed_size",
                                "scratch_ops",
                            )
                        )
                    }
                    assert {"tail", "same_tile"} <= valid
                    names = ["split"] + [name for name in configs if name in valid]
                graphs = {}
                counts = {}
                for name in names:
                    cfg = None if name == "split" else configs[name]
                    for repack in (False, True):
                        g, c = capture(partial(dispatch, a, w, raw, out, cfg, repack))
                        assert c == 1 + int(name == "split") + int(repack), (
                            name,
                            repack,
                            c,
                        )
                        counts[name, repack] = c
                        out.fill_(float("nan"))
                        g.replay()
                        torch.testing.assert_close(
                            out[rr[:, None], cc].cpu(), ref, atol=0, rtol=0
                        )
                        if name == "split" and not repack:
                            expected = out.clone()
                        assert torch.equal(out, expected), name
                        graphs[name, repack] = g
                times = measure(graphs)
                for name in ["tail", *configs, "split"] if seed == 409 else names:
                    key = "same_tile" if name == "split" else name
                    cfg = tail if key == "tail" else configs[key]
                    row = dict(
                        m=m,
                        n=n,
                        k=k,
                        seed=seed,
                        variant=name,
                        prepared=times.get((name, False)),
                        raw=times.get((name, True)),
                        prepared_kernels=counts.get((name, False)),
                        raw_kernels=counts.get((name, True)),
                        **meta[key],
                        **asdict(cfg),
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    print(n, seed, name, row["prepared"], row["raw"], flush=True)
                f.flush()
                if seed == 409:
                    finalists = {"split", "same_tile"}
                    for repack in (False, True):
                        finalists.update(
                            sorted(names[1:], key=lambda name: times[name, repack])[:2]
                        )
                    names = [name for name in names if name in finalists]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), parser.parse_args().check_only)
