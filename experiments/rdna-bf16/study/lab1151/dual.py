"""Run the shared two-output tests on the 8060S, optionally with real weights."""

from pathlib import Path
import argparse
import sys

import torch
from vllm.config import VllmConfig, set_current_vllm_config

ROOT = Path(__file__).resolve().parent
# The shared runner imports its neighboring modules as a script.
sys.path.insert(0, str(ROOT.parent / "lab1100"))
from pair_bench import main

sys.path.pop(0)


def checkpoint_factory(qsa, captured):
    from checkpoint import loaded
    from safetensors.torch import load_file

    qw, bw = (loaded(i, "cuda") for i in ((110, 116) if qsa else (109, 115)))
    ids = [i for i in range(40) if (i % 4 == 3) == qsa]

    def fill(shape, layers):
        m, n, aux, k, _, _ = shape
        if n != (9216 if qsa else 12288):
            return
        assert aux == (640 if qsa else 64) and len(layers) == len(qw) == len(bw)
        data = None
        if captured:
            path = ROOT / "runs" / "stack_inputs" / f"{m}.safetensors"
            data = load_file(str(path))
            assert data["before"].shape == (40, m, k)
            idx = torch.arange(96, device=qw[0].device)
            check = [
                w[(idx * 107 + 5) % len(w), (idx * 307 + 71) % w.size(1)]
                for j in range(len(ids))
                for w in (qw[j], bw[j])
            ]
            assert torch.equal(
                data["samples"].reshape(40, 3, -1)[ids, :2],
                torch.stack(check).cpu().reshape(len(ids), 2, -1),
            )
        for i, ((x, q, b), *_) in enumerate(layers):
            q.copy_(qw[i])
            b.copy_(bw[i])
            if data is not None:
                x.copy_(data["before"][ids[i]])
        print("checkpoint", m, len(layers), "captured inputs", captured)

    return fill


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--aa", action="store_true")
    p.add_argument("--real", action="store_true")
    p.add_argument("--captured", action="store_true")
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--tail", action="store_true")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--qsa", action="store_true")
    args = p.parse_args()
    assert not args.captured or args.real
    if args.hybrid:
        assert not args.tail
        import pair_bench
        from lab1151.rdna_linear.hybrid_pair import prepare as hybrid_prepare

        pair_bench.prepare = hybrid_prepare
    if args.tail:
        # Keep the experimental two-tile kernels out of the worker. Use
        # ordinary plans for the challenger race's baseline pair.
        import pair_bench
        from lab1201.tail.rdna_linear.paired import prepare as experimental

        original = pair_bench.prepare

        def tail(shape, spec):
            fn = (
                experimental
                if {"uniform_tail", "auxiliary"} & spec["config"].keys()
                else original
            )
            return fn(shape, spec)

        pair_bench.prepare = tail
    import pair_bench
    import graph_events

    pair_bench.sample = graph_events.sample
    measure = pair_bench.measure

    def measured(*params):
        return dict(clock=graph_events.CLOCK, **measure(*params))

    pair_bench.measure = measured
    args.layers = (10 if args.qsa else 30) if args.real else 1
    args.part, args.parts = 0, 1
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        if args.real:
            args.fill = checkpoint_factory(args.qsa, args.captured)
        main(args)
