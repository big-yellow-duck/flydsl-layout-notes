"""Run in the isolated build directory produced by reproduce.py."""

import contextlib
import csv
import importlib
import io
import os
import random
import statistics
import sys
import tempfile
from pathlib import Path

import torch
from tune import fixture, resources


def measure(graphs):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {key: [] for key in graphs}
    keys = list(graphs)
    rng = random.Random(23)
    for i in range(18):
        rng.shuffle(keys)
        for key in keys:
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            if i >= 3:
                times[key].append(start.elapsed_time(end) * 1000)
    return {key: round(statistics.median(t), 3) for key, t in times.items()}


def graph(run):
    run()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured, stream=torch.cuda.current_stream()):
        run()
    return captured


def schedule(kernel, m, n, k):
    if m <= 512:
        return kernel.PRESETS[m, n, k]
    return kernel.NvFp4GemmConfig(
        256 if n == 5120 else 128,
        128,
        64,
        4 if n == 5120 else 2,
        2,
        k_unroll=1,
        left_in_registers=False,
        paired_weight_loads=True,
        b_lds_mode="padding_swizzle" if n == 5120 else "padding",
    )


def compare(kernels, folder, m, n, k, seed, cache, writer, stream, configs=None):
    (a, panels, raw), out, (rr, cc, ref) = fixture(m, n, k, seed)
    graphs = {}
    metadata = {}
    for name, kernel in kernels.items():
        cfg = configs[name] if configs else schedule(kernel, m, n, k)

        def run(repack=False, cfg=cfg, mod=kernel):
            w = mod.repack_nvfp4_weights(*raw) if repack else panels
            mod.matmul_nvfp4_repacked(a, w, config=cfg, out=out)

        key = kernel.__name__, n, k, cfg
        if key not in cache:
            for file in folder.rglob("*final_isa.s"):
                file.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                run()
            asm = next(folder.rglob("*final_isa.s")).read_text()
            cache[key] = dict(
                **resources(folder),
                **{
                    op: asm.count(op)
                    for op in (
                        "v_wmma",
                        "v_perm",
                        "v_pk_fma",
                        "v_dual_fmac",
                        "s_barrier_signal",
                        "s_wait_loadcnt",
                    )
                },
            )
        meta = cache[key]
        metadata[name] = meta
        if any(
            meta[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        ):
            continue
        for raw_input in (False, True):
            g = graph(lambda raw_input=raw_input: run(raw_input))
            out.fill_(float("nan"))
            g.replay()
            torch.testing.assert_close(out[rr[:, None], cc].cpu(), ref, rtol=0, atol=0)
            if name == "solution" and not raw_input:
                expected = out.clone()
            assert torch.equal(out, expected), name
            graphs[name, raw_input] = g
    timings = measure(graphs)
    for name, meta in metadata.items():
        row = dict(
            m=m,
            n=n,
            k=k,
            seed=seed,
            variant=name,
            prepared=timings.get((name, False)),
            raw=timings.get((name, True)),
            **meta,
        )
        if stream.tell() == 0:
            writer.fieldnames = list(row)
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        print(
            m,
            n,
            seed,
            name,
            row["prepared"],
            row["raw"],
            meta["vgpr_count"],
            flush=True,
        )


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.cuda.stream(torch.cuda.Stream()),
        open(sys.argv[1], "w") as stream,
    ):
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        kernels = {
            name: importlib.import_module(name) for name in ["solution", *sys.argv[2:]]
        }
        writer = csv.DictWriter(stream, fieldnames=[], lineterminator="\n")
        cache = {}
        for m in map(int, os.getenv("ROWS", "128 4096 8192").split()):
            for n, k in ((5120, 17408), (17408, 5120)):
                for seed in (23, 107, 919):
                    compare(kernels, Path(tmp), m, n, k, seed, cache, writer, stream)


if __name__ == "__main__":
    main()
