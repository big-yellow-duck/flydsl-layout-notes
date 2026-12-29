"""Collect a separate counter pass on the full layer with a dispatch delimiter."""

import argparse
import ctypes
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from common import MOE, SHAPES, append, device, digest, error, lesson, matched_inputs
from compare import reference, samples


@flyc.kernel
def _boundary_impl(marker: fx.Tensor):
    if fx.thread_idx.x == 0:
        marker[0] = fx.Int32(1)


@flyc.jit
def _launch_boundary_impl(marker, stream: fx.Stream):
    _boundary_impl(marker).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def profile(selector, oracle, model, m, rounds, lib):
    case = matched_inputs(model, m, mib=256)
    x, banks, weights, ids, act, counts, seed = case
    assert samples(model, m)["counts"] == counts
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    expected = reference(case, oracle)
    work = {
        name: torch.empty(size, dtype=dtype, device=x.device)
        for name, size, dtype in selector._workspace_spec(shape)
    }
    out = torch.empty_like(x)
    marker = torch.zeros(1, dtype=torch.int32, device=x.device)
    stream = fx.Stream(torch.cuda.current_stream())

    def call(bank):
        selector.moe_nvfp4(
            x, *bank, weights, ids, activation=act, out=out, workspace=work
        )

    call(banks[0])
    _launch_boundary_impl(marker, stream)
    checks = []
    for _ in range(rounds):
        # The bank under observation is always followed by every other
        # checkpoint before we measure it again.
        for bank in banks:
            call(bank)
        marker.zero_()
        torch.cuda.synchronize()
        assert lib.roctxProfilerResume(ctypes.c_uint64(0)) == 0
        try:
            call(banks[0])
            # A one-wave sentinel permits variable launch counts, including
            # a different number of channel windows on every case.
            _launch_boundary_impl(marker, stream)
            torch.cuda.synchronize()
        finally:
            assert lib.roctxProfilerPause(ctypes.c_uint64(0)) == 0
        assert marker.item() == 1
        checks.append(error(out, expected))

    return {
        "model": model,
        "m": m,
        "label": selector.select_config(*shape),
        "seed": seed,
        "active": sum(bool(n) for n in counts),
        "copies": len(banks),
        "checks": checks,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.out.exists() or not __debug__:
        raise ValueError("Choose a new output path and enable Python assertions.")
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    oracle = lesson(MOE, 4)
    selector = lesson(args.lessons, 8)
    append(
        args.out,
        {
            "device": device(),
            "driver": digest(__file__),
            "oracle": digest(oracle.__file__),
            "selector": digest(selector.__file__),
            "mib": 256,
            "rounds": args.rounds,
        },
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for model in args.models:
            for m in args.ms:
                record = profile(selector, oracle, model, m, args.rounds, lib)
                append(args.out, record)
                print(record["label"], record["active"], flush=True)


if __name__ == "__main__":
    main()
