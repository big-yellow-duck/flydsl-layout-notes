"""Measure repeated graph replay and first use after eviction on each round."""

import torch


def race(graphs, eviction=None, rounds=24):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(graph, reps, flush):
        if flush:
            eviction.add_(0.25)
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / reps

    repeats = min(100, max(1, round(3000 / sample(graphs["vllm"][0], 3, False))))
    keys = list(graphs)
    t = {k: [] for k in keys}
    cold = {k: [] for k in keys} if eviction is not None else None
    for i in range(rounds + 3):
        for name in keys:
            if cold is not None:
                us = sample(graphs[name][0], 1, True)
                if i >= 3:
                    cold[name].append(us)
            v = sample(graphs[name][0], repeats, False)
            if i >= 3:
                t[name].append(v)
        keys = keys[1:] + keys[:1]
        if (i + 1) % len(keys) == 0:
            keys.reverse()
    return t, cold
