"""Replay the 81 HC up operations with saved, per-layer Qwen4 activations.

Inputs and reference outputs come from capture_hc.py. The three code paths
see identical data, including a single compact final mixer. Each result is
the cost of the complete stack of up operations (SiLU through gated mean).
The inputs are held fixed, so errors do not propagate between layers.
"""

import argparse
import itertools
import json
import os
import random
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.qwen4_exp.amd.ops.rdna import hc_silu_up_mix
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from integration import Dispatcher, _override, _plans, _specs, hc
from hc_gated.bench import load_weights, hc_silu, hc_gate_mix
from graph_events import CLOCK, sample
from hc_gated.eager import layer
from hc_gated.check import error, reference
from hc_gated.plans import GRAPHS

ROOT = Path(__file__).resolve().parent / "runs"
ARCH = "gfx1151"


class Switch:
    impl = staticmethod(rocm_unquantized_gemm_impl)

    def __call__(self, a, b, bias=None):
        return self.impl(a, b, bias)


class Work:
    def __init__(self, switch, op, inputs, use_patch, native, capture):
        self.op = op
        self.switch = switch
        self.inputs = inputs
        self.patch = use_patch
        self.native = native
        self.graph = None
        self.replay()
        self.replay()
        if capture:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                self.replay()
            self.graph = g

    def replay(self):
        if self.graph is not None:
            self.graph.replay()
            return
        self.switch.impl = self.op
        outputs = []
        for x, a, up in self.inputs:
            y = hc.project(x, a, up, 4, self.native) if self.patch else None
            if y is None:
                if self.native:
                    y = hc_silu_up_mix(x, a, up.weight)
                else:
                    y = hc_gate_mix(x, up(hc_silu(a, 4)), 4)
            outputs.append(y)
        self.outputs = outputs


def materialize(m, layers):
    capture = load_file(str(ROOT / "hc_inputs" / f"{m}.safetensors"))
    i = torch.arange(96, device="cuda")
    checks = torch.stack(
        [up.weight[(i * 73 + 257) % 8192, (i * 79 + 5) % 256] for up in layers]
    ).cpu()
    assert torch.equal(checks, capture["samples"])
    inputs = []
    for j, up in enumerate(layers):
        pitch = 272 if j < 80 else 256
        t = torch.full((m, pitch), float("nan"), device="cuda", dtype=torch.bfloat16)[
            :, :256
        ]
        t.copy_(capture["a"][j])
        x = capture["x"][j].to("cuda")
        assert t.stride() == (pitch, 1) and x.stride() == (8192, 1)
        inputs.append((x, t, up))
    return inputs, capture["y"].to("cuda")


def run_case(m, layers, switch, gemm, dispatcher, args, capture):
    inputs, original = materialize(m, layers)
    native = m in (1, 2, 4)
    dispatcher.captured.clear()
    candidates = []
    for i in range(4):
        impl = rocm_unquantized_gemm_impl if i in (0, 1) else gemm
        candidates.append(Work(switch, impl, inputs, i == 3, native, capture))
    table = hc.specs(ARCH, not capture)
    active = {k: v for k, v in table.items() if k[0] == m}
    if capture:
        assert set(active) == dispatcher.captured and not dispatcher.cold_misses
        assert not gemm.cold_misses
    for work in candidates:
        for y in work.outputs:
            y.fill_(float("nan"))
        work.replay()
    stats = {"stock": [0.0] * 4, "captured": [0.0] * 4, "fp32": [0.0] * 4}
    diffs = [0] * 4
    for j, (x, a, up) in enumerate(inputs):
        _, fp = reference(a, up.weight, x)
        stock = candidates[0].outputs[j]
        for i, work in enumerate(candidates):
            y = work.outputs[j]
            assert y.is_contiguous() and y.shape == (m, 2048) and y.dtype == x.dtype
            for name, ref in (
                ("captured", original[j]),
                ("fp32", fp),
                ("stock", stock),
            ):
                delta = error(y, ref)
                if not delta < 0.006:
                    raise ValueError((m, capture, j, i, name, delta))
                stats[name][i] = max(stats[name][i], delta)
            diffs[i] += int((y != original[j]).sum())
    assert diffs[0] == diffs[1] and stats["stock"][1] == 0
    orders = list(itertools.permutations(range(4))) * (args.rounds // 24)
    random.Random(args.seed + int(capture) * 1000 + m).shuffle(orders)
    evict = torch.ones(64 << 20, device="cuda")
    times = [[] for work in candidates]
    for step in range(-2, args.rounds):
        for i in orders[step]:
            evict.sum()
            t = sample(candidates[i], 1)
            if step >= 0:
                times[i].append(t)
    shape = (m, 8192, 256, 256)
    return dict(
        m=m,
        mode="graph" if capture else "eager",
        clock=CLOCK,
        seed=args.seed,
        reverse=args.reverse,
        order=orders,
        times=times,
        errors=stats,
        differing=diffs,
        elements=original.numel(),
        layers=len(inputs),
        fused=sum(80 if k[-1] == 272 else 1 for k in active),
        configs={str(k[-1]): v for k, v in active.items()},
        control="p0_fused"
        if native
        else _specs(ARCH, not capture, "vllm").get(shape, "stock"),
    )


def run(args):
    dev = torch.device("cuda", 0)
    assert torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0] == ARCH
    assert args.rounds >= 24 and not args.rounds % 24
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        layers = [layer(b) for b in load_weights(Path(os.environ["MODEL_PATH"]))]
        assert len(layers) == 81
        switch = Switch()
        lib = _override(switch)
        assert lib is not None
        options = dict(
            capturing=torch.cuda.is_current_stream_capturing, in_forward=lambda: True
        )
        gemm = Dispatcher(dev, rocm_unquantized_gemm_impl, *_plans(ARCH), **options)
        dispatcher = hc.HCDispatcher(
            dev,
            ARCH,
            hc.plans(hc.specs(ARCH)),
            hc.plans(hc.specs(ARCH, True)),
            **options,
        )
        hclib = hc.register(dispatcher)
        assert hclib is not None
        hc._direct_ops[hc.NAME] = getattr(torch.ops.rdna_flydsl_bf16, hc.NAME)
        work = list(itertools.product(args.ms, (True,)))
        try:
            with (ROOT / (args.tag + ".jsonl")).open("x") as f:
                for m, capture in reversed(work) if args.reverse else work:
                    row = run_case(m, layers, switch, gemm, dispatcher, args, capture)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(m, row["mode"], row["fused"], row["differing"], flush=True)
        finally:
            hc._direct_ops.pop(hc.NAME)
            del hclib, lib


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument(
        "--ms", type=lambda s: tuple(map(int, s.split(","))), default=GRAPHS
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reverse", action="store_true")
    torch.set_num_threads(2)
    run(parser.parse_args())
