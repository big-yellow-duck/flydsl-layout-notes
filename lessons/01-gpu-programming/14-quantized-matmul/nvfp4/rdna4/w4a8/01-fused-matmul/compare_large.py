"""Recheck the three fastest spill-free schedules against BF16 pipelines."""

import csv
import random
import statistics
from dataclasses import asdict

import torch
from large_decode import expand
from solution import (
    PRESETS,
    NvFp4GemmConfig,
    NvFp4RowSplitConfig,
    matmul_nvfp4_repacked,
    repack_nvfp4_weights,
)
from tune import fixture
from tune_large import PROJECTIONS, ROOT, ROWS


def capture(run):
    for _ in range(2):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    return graph


def timings(graphs, repeats=15, *, samples=None):
    order = list(graphs)
    rng = random.Random(96)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    results = {name: [] for name in order}
    for i in range(repeats + 3):
        rng.shuffle(order)
        for name in order:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if i >= 3:
                results[name].append(start.elapsed_time(end) * 1e3)
    if samples is not None:
        samples.update(results)
    return {name: round(statistics.median(times), 3) for name, times in results.items()}


def shortlist(rows, m, n, k):
    valid = [
        r
        for r in rows
        if (int(r["m"]), int(r["n"]), int(r["k"])) == (m, n, k) and r["status"] == "ok"
    ]
    for row in sorted(valid, key=lambda r: float(r["us"]))[:3]:
        yield schedule_from_row(row), row


def schedule_from_row(row):
    """Restore a single tile schedule or a measured bulk/tail pair."""
    cfg = NvFp4GemmConfig(
        **{
            key: (row[key] == "True" if type(val) is bool else type(val)(row[key]))
            for key, val in asdict(NvFp4GemmConfig()).items()
        }
    )
    split = int(row.get("split_row", 0))
    if split:
        tail = PRESETS[16, int(row["n"]), int(row["k"])]
        return NvFp4RowSplitConfig(split, cfg, tail)
    return cfg


def measured_schedule(m, n, k):
    """Get the measured gfx1201 WMMA schedule for an exact projection shape."""
    with (ROOT / "comparison.csv").open() as f:
        for row in csv.DictReader(f):
            if tuple(int(row[key]) for key in ("m", "n", "k")) == (m, n, k):
                return schedule_from_row(row)
    raise KeyError((m, n, k))


def decoded(raw):
    packed, scales, factor = raw
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    lut = torch.cat((lut, -lut))
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(1).int()
    return (
        lut[codes]
        * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
        * factor
    ).bfloat16()


def check(graph, out, expected):
    out.fill_(float("nan"))
    graph.replay()
    if not torch.equal(out, expected):
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


def compare(rows, m, n, k, *, config=None):
    (a, panels, raw), out, (rr, cc, sample) = fixture(m, n, k, 917)
    prepared = panels.packed, panels.scales, panels.multiplier
    reference = decoded(raw)
    dense = torch.empty_like(reference)
    left = a.bfloat16()
    expected = torch.mm(left, reference.T)
    torch.testing.assert_close(expected[rr[:, None], cc].cpu(), sample, atol=0, rtol=0)

    decoders = {}
    for name, inputs in (("raw", raw), ("panels", prepared)):
        for threads in (64, 128, 256, 512):
            graph = capture(
                lambda inputs=inputs, threads=threads: expand(inputs, dense, threads)
            )
            check(graph, dense, reference)
            decoders[name, threads] = graph
    decode_times = timings(decoders)

    def best(name):
        return min((64, 128, 256, 512), key=lambda t: decode_times[name, t])

    def bf16(inputs, threads):
        if inputs is not None:
            expand(inputs, dense, threads)
        left.copy_(a)
        torch.mm(left, dense.T, out=out)

    def fused(config, repack=False):
        weights = repack_nvfp4_weights(*raw) if repack else panels
        matmul_nvfp4_repacked(a, weights, config=config, out=out)

    if config is None:
        choices = list(shortlist(rows, m, n, k))
        assert len(choices) == 3
        if m == 8196:
            bulk, meta = next(shortlist(rows, 8192, n, k))
            choices.append((NvFp4RowSplitConfig(8192, bulk, PRESETS[16, n, k]), meta))
        finalists = {
            i: capture(lambda c=c: fused(c)) for i, (c, _) in enumerate(choices)
        }
        for graph in finalists.values():
            check(graph, out, expected)
        times = timings(finalists, 7)
        idx = min(times, key=times.get)
        winner, record = choices[idx]
        selected = finalists[idx]
    else:
        winner, record = config, {}
        selected = capture(lambda: fused(winner))
    graphs = {
        "wmma": selected,
        "bf16": capture(lambda: bf16(prepared, best("panels"))),
        "raw_wmma": capture(lambda: fused(winner, True)),
        "raw_bf16": capture(lambda: bf16(raw, best("raw"))),
        "cached_bf16": capture(lambda: bf16(None, 0)),
        "mm_only": capture(lambda: torch.mm(left, dense.T, out=out)),
    }
    for graph in graphs.values():
        check(graph, out, expected)
    samples = {}
    medians = timings(graphs, samples=samples)
    spread = {}
    for key, values in samples.items():
        q1, _, q3 = statistics.quantiles(values, n=4)
        spread[key + "_q1"] = round(q1, 3)
        spread[key + "_q3"] = round(q3, 3)
    split = isinstance(winner, NvFp4RowSplitConfig)
    cast_us = timings({"cast": capture(lambda: left.copy_(a))})["cast"]
    return dict(
        m=m,
        n=n,
        k=k,
        **medians,
        cast=cast_us,
        decode_panels=decode_times["panels", best("panels")],
        decode_raw=decode_times["raw", best("raw")],
        panel_threads=best("panels"),
        raw_threads=best("raw"),
        wmma_tflops=round(2 * m * n * k / medians["wmma"] / 1e6, 2),
        bf16_tflops=round(2 * m * n * k / medians["bf16"] / 1e6, 2),
        vgprs=record.get("vgpr_count"),
        sgprs=record.get("sgpr_count"),
        split_row=winner.split_row if split else 0,
        **asdict(winner.bulk if split else winner),
        **spread,
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    with (ROOT / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / "comparison.csv").open("w") as f,
    ):
        writer = None
        for n, k in PROJECTIONS:
            for m in ROWS:
                row = compare(rows, m, n, k)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    n,
                    m,
                    row["wmma"],
                    row["bf16"],
                    row["raw_wmma"],
                    row["raw_bf16"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
