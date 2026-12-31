"""Measure event intervals bracketing graph replay on its current HIP stream."""

from math import isfinite
from unittest.mock import patch


def trial(graphs, rounds, seed, evict, count, *, _run=None):
    import torch

    from hc_gated import bench

    stream = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    # Materialize both events outside every timed interval.
    start.record(stream)
    stop.record(stream)
    stop.synchronize()

    def sample(graph, reps):
        assert reps > 0 and torch.cuda.current_stream() == stream
        start.record(stream)
        for _ in range(reps):
            graph.replay()
        stop.record(stream)
        stop.synchronize()
        elapsed = start.elapsed_time(stop) * 1000.0 / reps
        assert 0.0 < elapsed and isfinite(elapsed)
        return elapsed

    # Keep the baseline's method orders, displacements and repeat policy.
    with patch.object(bench, "sample", sample):
        run = bench.trial if _run is None else _run
        data = run(graphs, rounds, seed, evict, count)
    return {**data, "clock": "hip_event"}


def main():
    import runpy
    import sys
    from functools import partial

    from hc_gated import bench

    module = sys.argv.pop(1)
    assert module in ("hc_gated.dot_lab.rematch", "hc_down_lab.bench")
    with patch.object(bench, "trial", partial(trial, _run=bench.trial)):
        runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
