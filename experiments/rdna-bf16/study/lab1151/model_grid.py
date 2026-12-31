"""Trace the descriptor chosen by vLLM and the actual HIP launches on a larger grid.

Run through run.sh with TRACE=1 in a single process. The observation hook calls
the original dispatch exactly once. No manual capture sizes are provided.
"""

from contextlib import contextmanager
from collections import defaultdict
from unittest.mock import patch
import json
import os

import profile_model
from integration import Dispatcher
from vllm.v1.worker.gpu import model_runner


def main():
    maximum = int(os.getenv("GRID_LIMIT", "64"))
    assert maximum in (8, 16, 32, 64)
    batches = [
        b
        for b in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64)
        if b <= maximum
    ]
    cases = [(b, 32) for b in batches]
    cases.extend((1, m) for m in (16, 31, 64, 127, 128, 129))
    traced = defaultdict(list)
    heads = defaultdict(list)
    active = []
    project = Dispatcher.__call__

    def record(dispatcher, x, weight, bias=None):
        # Only the live invocation can record a Python hook. Graph node counts
        # are checked against ROCm instead. Leave the dispatcher unmodified.
        if active and weight.ndim == 2 and weight.size(0) == 248320:
            key = (x.size(0), weight.size(0), weight.size(1), weight.stride(0))
            heads[active[-1]].append(
                dict(
                    m=key[0],
                    pitch=key[3],
                    selected=key in dispatcher.eager,
                    capturing=dispatcher.capturing(),
                )
            )
        return project(dispatcher, x, weight, bias)

    original = profile_model.region
    dispatch = model_runner.dispatch_cg_and_sync_dp

    @contextmanager
    def trace(tag):
        def observe(manager, num_reqs, num_tokens, uniform, *args, **kwargs):
            result = dispatch(manager, num_reqs, num_tokens, uniform, *args, **kwargs)
            desc, _ = result
            traced[tag].append(
                dict(
                    requests=num_reqs,
                    scheduled=num_tokens,
                    uniform=uniform,
                    mode=desc.cg_mode.name,
                    rows=desc.num_tokens,
                    padded_reqs=desc.num_reqs,
                )
            )
            return result

        with (
            patch.object(model_runner, "dispatch_cg_and_sync_dp", observe),
            original(tag),
        ):
            active.append(tag)
            try:
                yield
            finally:
                active.pop()
        print("GRAPH", tag, traced[tag])
        (profile_model.out / "decisions.json").write_text(json.dumps(traced, indent=2))

    with (
        patch.object(profile_model, "region", trace),
        patch.object(Dispatcher, "__call__", record),
    ):
        profile_model.main(cases, maximum)
    (profile_model.out / "head_rows.json").write_text(json.dumps(heads, indent=2))
    assert len(traced) == len(cases) * 2
    for label, items in traced.items():
        assert len(items) == (5 if label.startswith("decode") else 1), (
            label,
            len(items),
        )
        assert all(d == items[0] for d in items)


if __name__ == "__main__":
    main()
