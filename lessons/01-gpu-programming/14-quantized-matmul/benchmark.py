"""Shared GPU graph capture and timing for the quantized matmul lessons."""

import math
import random
import statistics

import torch


def graph_timing_events():
    """Record these as GPU graph nodes on every replay."""
    return tuple(torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))


def capture(
    callback,
    flip_inputs,
    output,
    sentinel,
    expected,
    graph_gemms,
    *,
    events=None,
    input_checks=(),
):
    def check(reference):
        torch.testing.assert_close(output, reference, rtol=0.016, atol=0.03125)
        assert torch.all(sentinel == -99).item(), "Output sentinel changed"

    output.fill_(float("nan"))
    callback()
    torch.cuda.synchronize()
    check(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if events is not None:
            events[0].record()
        for _ in range(graph_gemms):
            callback()
        if events is not None:
            events[1].record()
    # Replay must read the modified input and overwrite the poisoned output.
    for change, restore, reference in (
        (flip_inputs, flip_inputs, -expected),
        *input_checks,
    ):
        change()
        try:
            output.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            check(reference)
        finally:
            restore()
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check(expected)
    return graph


def measure(graphs, graph_gemms, batches, replays, seed, *, events=None):
    samples = {name: [] for name in graphs}
    orders = []
    rng = random.Random(seed)
    for _ in range(batches):
        order = list(graphs)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            if events is not None:
                start, end = events[name]
                elapsed = []
                for _ in range(replays):
                    graphs[name].replay()
                    # Wait for this replay before reading the reused event timestamps.
                    torch.cuda.current_stream().synchronize()
                    elapsed.append(start.elapsed_time(end))
                if not all(math.isfinite(ms) and ms > 0 for ms in elapsed):
                    raise RuntimeError(
                        "Expected positive finite GPU event durations inside the graph"
                    )
                samples[name].append(statistics.mean(elapsed) / graph_gemms)
                continue
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / (replays * graph_gemms))
    return (
        {name: statistics.median(values) for name, values in samples.items()},
        samples,
        orders,
    )


def wins_each_round(rounds, candidate, control):
    return all(
        statistics.median(
            measured / baseline
            for measured, baseline in zip(
                row["samples_ms"][candidate], row["samples_ms"][control], strict=True
            )
        )
        < 1
        for row in rounds
    )
