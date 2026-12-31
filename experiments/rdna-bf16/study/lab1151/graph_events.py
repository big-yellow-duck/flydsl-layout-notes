"""Elapsed device time for a single captured replay.

Use a separate HIP event interval for each launch. Inter-launch gaps, cache
displacement, numerical checks, event allocation and host waits stay outside
these intervals. Call from the same stream as the capture, outside capture.
"""

import math
import torch

CLOCK = "hip_event_per_replay"
_pairs = {}


def sample(graph, reps):
    assert reps > 0
    stream = torch.cuda.current_stream()
    pool = _pairs.setdefault((stream.device.index, stream.cuda_stream), [])
    while len(pool) < reps:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        # Force lazy initialization outside the measured intervals.
        start.record(stream)
        end.record(stream)
        pool.append((start, end))
    windows = pool[:reps]
    for start, end in windows:
        start.record(stream)
        graph.replay()
        end.record(stream)
    windows[-1][1].synchronize()
    ms = [a.elapsed_time(b) for a, b in windows]
    if any(t <= 0 or not math.isfinite(t) for t in ms):
        raise ArithmeticError(f"Invalid event intervals in ms {ms}")
    return math.fsum(ms) * 1000 / reps
