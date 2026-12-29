"""Check request counters on read-only, write-only and copy kernels of known size."""

import argparse
import ctypes
from pathlib import Path

import torch
import triton
import triton.language as tl
from calibrate import _stream_read
from common import append, device, digest
from counters import PROFILES, calls, combine
from profile_layer import _launch_boundary_impl, fx
from tune import rows


@triton.jit
def _probe(x, y, BLOCK: tl.constexpr, COPY: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if COPY:
        value = tl.load(x + index)
    else:
        value = index * 4310123 + 9145061
    tl.store(y + index, value)


@torch.inference_mode()
def collect(out, rounds):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    header = {"device": device(), "driver": digest(__file__), "rounds": rounds}
    append(out, header)
    torch.manual_seed(741)
    stream = fx.Stream(torch.cuda.current_stream())
    marker = torch.zeros(1, device="cuda", dtype=torch.int32)
    _launch_boundary_impl(marker, stream)
    block = 4096
    for mib in (16, 128, 512):
        n = mib * 2**18
        x = torch.randn(n, device="cuda")
        y = torch.empty(n, dtype=torch.int32, device="cuda")
        reduced = x.new_empty(n // block)
        for mode in ("read", "write", "copy"):

            def run(mode=mode, n=n, x=x, y=y, reduced=reduced):
                if mode == "read":
                    _stream_read[(n // block,)](x, reduced, block, num_warps=4)
                else:
                    _probe[(n // block,)](
                        x.view(torch.int32), y, block, mode == "copy", num_warps=4
                    )

            run()
            for _ in range(rounds):
                torch.cuda.synchronize()
                assert lib.roctxProfilerResume(ctypes.c_uint64(0)) == 0
                try:
                    run()
                    _launch_boundary_impl(marker, stream)
                    torch.cuda.synchronize()
                finally:
                    assert lib.roctxProfilerPause(ctypes.c_uint64(0)) == 0
            if mode == "read":
                torch.testing.assert_close(
                    reduced, x.view(-1, block).sum(-1), atol=0.0002, rtol=0.0002
                )
            elif mode == "write":
                idx = torch.arange(n, device="cuda", dtype=y.dtype)
                assert (y == idx * 4310123 + 9145061).all()
            else:
                assert torch.equal(x.view(torch.int32), y)
            append(out, {"mib": mib, "mode": mode})


def summarize(folder, out):
    records = {}
    streams = {}
    for tag, fields in PROFILES.items():
        records[tag] = list(rows(folder / f"{tag}.jsonl"))
        streams[tag] = iter(
            calls(folder / tag / "layer_counter_collection.csv", fields)
        )
    assert records["read"] == records["write"]
    header, *cases = records["read"]
    assert header["driver"] == digest(__file__)
    append(out, header)
    for case in cases:
        measurements = []
        for _ in range(header["rounds"]):
            (data,) = combine(next(streams["read"]), next(streams["write"]))
            measurements.append(data)
        scale = case["mib"] * 2**20 * len(measurements)
        reads = sum(v[2] * 1024 for v in measurements) / scale
        writes = sum((v[3] + v[4]) * 32 for v in measurements) / scale
        print(case["mode"], case["mib"], round(reads, 4), round(writes, 4))
        append(out, case | {"samples": measurements, "read": reads, "write": writes})
    assert all(not list(s) for s in streams.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.out.exists() or not __debug__:
        raise ValueError("Choose a new output file and enable assertions.")
    if args.summarize:
        summarize(args.summarize, args.out)
    else:
        collect(args.out, args.rounds)
