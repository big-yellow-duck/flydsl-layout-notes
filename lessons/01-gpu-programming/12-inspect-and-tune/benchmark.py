"""Compare the GPU-event bandwidth of two native copy widths."""

import argparse
import json
import statistics

import torch
from solution import copy_tiles


def measure(copy_tiles, source, out, width):
    # Compile and warm up before starting any event measurements.
    for _ in range(3):
        copy_tiles(source, out=out, width=width)
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(20):
            copy_tiles(source, out=out, width=width)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 20)
    # Some GPU/driver combinations report zero even for completed work.
    milliseconds = statistics.median(samples)
    return milliseconds if milliseconds > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(32, 128))
    parser.add_argument("--practice", action="store_true")
    args = parser.parse_args()
    if args.practice:
        from practice import copy_tiles as launch
    else:
        launch = copy_tiles

    widths = (args.width,) if args.width else (32, 128)
    count = 2**20
    source = torch.arange(count, dtype=torch.float32, device="cuda")
    out = torch.empty_like(source)
    results = []
    for width in widths:
        out.fill_(-1)
        launch(source, out=out, width=width)
        torch.testing.assert_close(out, source)
        milliseconds = measure(launch, source, out, width)
        # Effective read+write traffic, not a measurement of DRAM transactions.
        bandwidth = (
            2 * count * source.element_size() / (milliseconds * 1e6)
            if milliseconds is not None
            else None
        )
        results.append(
            {
                "atom_bits": width,
                "ms": round(milliseconds, 4) if milliseconds is not None else None,
                "effective_GB_s": round(bandwidth, 2)
                if bandwidth is not None
                else None,
                "timing_status": "ok"
                if milliseconds is not None
                else "GPU event timing unavailable",
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
