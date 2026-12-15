"""Measure complete graph replays and reject spills using the emitted gfx12 ISA."""

import argparse
import contextlib
import csv
import io
import os
import re
import statistics
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import torch


def resources(directory, instruction="v_wmma_f32_16x16x16_fp8_fp8"):
    asm = "\n".join(p.read_text() for p in directory.rglob("*final_isa.s"))
    if instruction not in asm:
        raise RuntimeError(f"Missing {instruction} in ISA dump")
    fields = {}
    for key in (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private_segment_fixed_size",
    ):
        values = [int(x) for x in re.findall(r"\." + key + r":\s+(\d+)", asm)]
        if len(values) != 1:
            raise RuntimeError(f"Missing kernel metadata for {key}: {values}")
        fields[key] = max(values)
    fields["scratch_ops"] = len(re.findall(r"\bscratch_(?:load|store)", asm))
    return fields


def fixture(m, n, k, seed):
    from solution import repack_nvfp4_weights

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def random(low, high, shape):
        return torch.randint(
            low, high, shape, device="cuda", generator=gen, dtype=torch.int32
        )

    a = (random(-4, 5, (m, k)).float() * 0.5).to(torch.float8_e4m3fn)
    b = random(0, 256, (n, k // 2)).byte()
    scales = random(48, 65, (n, k // 16)).byte()
    factor = torch.tensor([0.75], device="cuda")
    rows = torch.linspace(0, m - 1, min(32, m)).long()
    cols = torch.linspace(0, n - 1, min(64, n)).long()
    raw = b[cols.cuda()].cpu()
    codes = torch.stack((raw % 16, raw // 16), -1).flatten(1).long()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = torch.cat((levels, -levels))[codes]
    weights = values * scales[cols.cuda()].cpu().view(
        torch.float8_e4m3fn
    ).float().repeat_interleave(16, 1)
    ref = (
        (
            a.view(torch.uint8)[rows.cuda()].cpu().view(torch.float8_e4m3fn).float()
            @ weights.T
        )
        * 0.75
    ).bfloat16()
    inputs = (a, repack_nvfp4_weights(b, scales, factor), (b, scales, factor))
    return (
        inputs,
        torch.empty((m, n), device="cuda", dtype=torch.bfloat16),
        (rows.cuda(), cols.cuda(), ref),
    )


def bench(cases, config, folder, repeats, cache, include_repack=False):
    from solution import matmul_nvfp4_repacked, repack_nvfp4_weights

    def run():
        for (a, panels, raw), out, _ in cases:
            weights = repack_nvfp4_weights(*raw) if include_repack else panels
            matmul_nvfp4_repacked(a, weights, config=config, out=out)

    if config not in cache:
        for f in folder.rglob("*final_isa.s"):
            f.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            run()
        cache[config] = resources(folder)
    meta = cache[config]
    if any(
        meta[key]
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        )
    ):
        return dict(**meta, status="spill")
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    for _, out, _ in cases:
        out.fill_(float("nan"))
    graph.replay()
    for _, out, (rows, cols, ref) in cases:
        torch.testing.assert_close(out[rows[:, None], cols].cpu(), ref, rtol=0, atol=0)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(repeats + 6):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / len(cases))
    times = times[6:]
    return dict(
        **meta,
        status="ok",
        us=round(statistics.median(times), 3),
        min_us=round(min(times), 3),
        max_us=round(max(times), 3),
    )


def candidates(m, n, k, cu):
    from solution import PRESETS, select_config
    from solution import NvFp4GemmConfig as C

    # Start with the original 20-CU selector, then evaluate the ROCm-reported multiprocessor count.
    for units in (20, cu):
        schedule = select_config(m, n, k, units, fp8_aligned=True)
        if isinstance(schedule, C):
            yield schedule
    # Include the per-shape winner from the wider course sweep.
    if (m, n, k) in PRESETS:
        yield PRESETS[m, n, k]
    direct = C(16, 16, 64, 1, 1, right_in_registers=True, b_lds_mode="baseline")
    if m <= 16:
        for split in (1, 2, 4, 8):
            yield replace(direct, split_k=split)
        yield replace(direct, stage_k=128, k_unroll=1)
        yield replace(direct, stage_k=32, k_unroll=4)
        yield replace(direct, wave_groups_n=4)
        yield replace(direct, workgroup_split_k=2)
        yield replace(direct, group_tile_n=32, stage_k=32, split_k=2)
        yield replace(direct, group_tile_n=32, stage_k=32, left_in_registers=False)
        yield C(16, 32, 64, 1, 1)
    else:
        for height, width, wm, wn in [
            (32, 32, 1, 1),
            (64, 64, 2, 2),
            (128, 64, 4, 2),
            (128, 128, 4, 4),
        ]:
            yield C(height, width, 32, wm, wn, 4, left_in_registers=False)
            yield C(height, width, 64, wm, wn, 4, k_unroll=1)
        yield replace(direct, traversal_group_m=8)
        yield replace(
            direct, group_tile_m=32, group_tile_n=32, stage_k=32, traversal_group_m=8
        )
        yield replace(
            direct,
            group_tile_n=32,
            stage_k=32,
            left_in_registers=False,
            traversal_group_m=4,
        )
        yield C(
            64,
            64,
            64,
            2,
            2,
            4,
            left_in_registers=False,
            b_lds_mode="padding_swizzle",
            palette_in_lds=True,
        )
        yield C(64, 64, 32, 2, 2, 4, wave_groups_m=2, b_lds_mode="baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=17408)
    parser.add_argument("--m", nargs="+", type=int, default=[1, 16, 128, 512])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.n, args.k, *args.m) < 1 or args.k % 16:
        parser.error("Expected positive sizes and repeats with complete K16 groups")
    torch.set_num_threads(4)
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.cuda.stream(torch.cuda.Stream()),
        args.csv.open("w") as file,
    ):
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        from solution import NvFp4GemmConfig as C

        fields = [
            "m",
            "n",
            "k",
            "prepared",
            *asdict(C()),
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
            "status",
            "us",
            "min_us",
            "max_us",
        ]
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        n, k = args.n, args.k
        cache = {}
        cu = torch.cuda.get_device_properties(0).multi_processor_count
        for m in args.m:
            cases = [fixture(m, n, k, 201 + i) for i in range(4)]
            timings = {}

            def measure(cfg, prepared, m=m, cases=cases, timings=timings):
                data = bench(cases, cfg, Path(tmp), args.repeats, cache, not prepared)
                writer.writerow(
                    dict(m=m, n=n, k=k, prepared=int(prepared), **asdict(cfg), **data)
                )
                file.flush()
                if prepared and data["status"] == "ok":
                    timings[cfg] = data["us"]
                print(
                    m,
                    prepared,
                    tuple(asdict(cfg).values()),
                    data.get("us", data["status"]),
                    data["vgpr_count"],
                    flush=True,
                )

            for cfg in dict.fromkeys(candidates(m, n, k, cu)):
                measure(cfg, True)
            best = min(timings, key=timings.get)
            for cfg in dict.fromkeys(
                (
                    best,
                    replace(best, left_cache_modifier=2),
                    replace(best, right_cache_modifier=2),
                    replace(best, right_cache_modifier=4, left_cache_modifier=4),
                    replace(
                        best, traversal_group_m=1 if best.traversal_group_m > 1 else 8
                    ),
                )
            ):
                if cfg not in timings:
                    measure(cfg, True)
            for cfg in dict.fromkeys(
                (next(iter(timings)), min(timings, key=timings.get))
            ):
                measure(cfg, False)


if __name__ == "__main__":
    main()
