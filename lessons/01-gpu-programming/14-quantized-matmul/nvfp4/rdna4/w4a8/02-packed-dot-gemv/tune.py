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


def resources(directory):
    asm = "\n".join(p.read_text() for p in directory.rglob("*final_isa.s"))
    if "v_dot4_f32_fp8_fp8" not in asm:
        raise RuntimeError("Missing native FP8 dot4 in ISA dump")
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
    from solution import matmul_nvfp4_packed_dot, repack_nvfp4_weights

    def run():
        for (a, panels, raw), out, _ in cases:
            weights = repack_nvfp4_weights(*raw) if include_repack else panels
            matmul_nvfp4_packed_dot(a, weights, config=config, out=out)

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


def candidates(m, n, k):
    from solution import Config as C
    from solution import _inherited

    yield _inherited(m, n, k)
    rows = min(1 << (m - 1).bit_length(), 8)
    for lanes in (4, 8, 16, 32):
        columns = 32 // lanes
        for waves, chunks in ((1, 2), (1, 4), (2, 2), (4, 2), (4, 4), (8, 2)):
            yield C(
                rows,
                columns,
                16 * lanes * waves * chunks,
                waves,
                lanes_per_column=lanes,
            )
        yield C(rows, columns * 2, 16 * lanes * 2, 1, lanes_per_column=lanes)
    if rows > 1:
        yield C(rows // 2, 8, 512, 4)
        yield C(rows // 2, 4, 512, 2, lanes_per_column=8)


def extra_candidates(m):
    from solution import Config as C

    rows = min(16, 1 << (m - 1).bit_length())
    for lanes in (2, 4, 8, 16):
        for waves in (1, 4):
            yield C(
                rows, 32 // lanes, 16 * waves * lanes, waves, lanes_per_column=lanes
            )
    if rows == 16:
        for lanes in (4, 8, 16):
            yield C(rows, 32 // lanes, 64 * lanes, 2, lanes_per_column=lanes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=17408)
    parser.add_argument("--m", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Sweep one K16 group per lane and wider M tiles",
    )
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
        from solution import Config as C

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
        for m in args.m:
            cache = {}
            cases = [fixture(m, n, k, 201 + i) for i in range(4)]
            timings = {}

            def measure(cfg, prepared, m=m, cases=cases, timings=timings, cache=cache):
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

            for cfg in dict.fromkeys(
                extra_candidates(m) if args.extra else candidates(m, n, k)
            ):
                measure(cfg, True)
            best = min(timings, key=timings.get)
            for cfg in dict.fromkeys(
                (
                    best,
                    replace(best, left_cache_modifier=2),
                    replace(best, right_cache_modifier=2),
                    replace(best, right_cache_modifier=4, left_cache_modifier=4),
                    replace(best, k_unroll=2),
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
