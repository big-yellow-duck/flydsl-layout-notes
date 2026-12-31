"""Use captured stock, saved partials and adversarial cancellation to identify the scalar tree."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import flydsl.expr as fx
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as native

from . import gate_partials

CHUNKS = (1, 2, 4, 8, 16, 32)


def trees(terms):
    for i, j, k, l in permutations(range(4)):
        if i > j:
            continue
        a, b, c, d = terms[i], terms[j], terms[k], terms[l]
        yield f"(({i}+{j})+{k})+{l}", ((a + b) + c) + d
        if i == 0 and k < l:
            yield f"({i}+{j})+({k}+{l})", (a + b) + (c + d)


def diagnose(m, n):
    x = torch.ones((m, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.full((1, 2112), float("nan"), dtype=x.dtype, device=x.device)[:, :2048]
    w.fill_(1)
    raw = torch.empty((len(CHUNKS), 64, 16), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()
    with_stream = fx.Stream(stream)
    left = x[:16]
    jobs = [
        gate_partials.build(left, w, t, c, with_stream)
        for c, t in zip(CHUNKS, raw, strict=True)
    ]

    def produce():
        y = native(x, w, None)[:16, 0]
        for c, t, fn in zip(CHUNKS, raw, jobs, strict=True):
            fn(left, w, t, c, with_stream)
        return y

    produce()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        ref = produce()
    graph.replay()
    assert (ref == 2048).all()
    blocks = raw.reshape(len(CHUNKS), 4, 16, 16)[:, :, : len(left)]
    assert (blocks == 512).all()
    refs, parts = [], []
    # The latter half uses exact powers in separate pairs of K16 subtiles.
    # This exposes the parenthesization even when the random gates all round equally.
    for i in range(2 * n):
        if i < n:
            x.normal_(std=(0.1, 1, 5.0)[i % 3])
            w.normal_(std=2048**-0.5)
        else:
            w.fill_(1)
            x.zero_()
            step = 2 ** (i % 6) * 16
            exps = torch.randint(1, 32, (m, 4), device=x.device)
            signs = torch.randint(0, 2, (m, 4), device=x.device) * 2 - 1
            vals = (signs * (2**exps).float()).bfloat16()
            # Inject a cancellation and two independent smaller terms.
            a, b = (i // 6) % 4, (i // 24) % 4
            if b == a:
                b = (a + 1) % 4
            vals[:, a] = 2 ** (25 + i % 6)
            vals[:, b] = -(2 ** (25 + i % 6))
            x[:, : step * 4 : step] = vals
        graph.replay()
        refs.append(ref.clone())
        parts.append(blocks[:, :, :, 0].clone())
        if i % 31 == 0:
            assert torch.equal(blocks, blocks[:, :, :, :1].expand_as(blocks))
            graph.replay()
            assert torch.equal(ref.view(torch.int16), refs[-1].view(torch.int16))
    target = torch.stack(refs).cpu()
    got = torch.stack(parts).cpu()
    assert torch.isfinite(got).all() and torch.isfinite(target).all()
    trials = {}
    for step, c in enumerate(CHUNKS):
        choices = []
        for formula, ans in trees(got[:, step].unbind(1)):
            mismatch = ans.bfloat16().view(torch.int16) != target.view(torch.int16)
            choices.append(
                {
                    "tree": formula,
                    "wrong": int(mismatch.sum()),
                    "random": int(mismatch[:n].sum()),
                    "cancel": int(mismatch[n:].sum()),
                }
            )
        trials[str(c)] = sorted(choices, key=lambda r: r["wrong"])
    print(
        m,
        target.numel(),
        [
            (
                c,
                top[0]["tree"],
                top[0]["wrong"],
                top[0]["random"],
                sum(t["wrong"] == 0 for t in top),
            )
            for c, top in trials.items()
        ],
        flush=True,
    )
    return {
        "m": m,
        "values": target.numel(),
        "trials": trials,
        "stock_sha": sha256(target.view(torch.int16).numpy().tobytes()).hexdigest(),
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ms", nargs="+", type=int, default=[8, 6, 7, 16, 24, 32, 40, 48, 56, 64]
    )
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--seed", type=int, default=347811)
    a = p.parse_args()
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    torch.manual_seed(a.seed)
    digest = sha256(
        Path(__file__).read_bytes() + Path(gate_partials.__file__).read_bytes()
    ).hexdigest()
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        a.out.open("x") as out,
    ):
        for m in a.ms:
            r = diagnose(m, a.samples * (4 if m == 8 else 1))
            print(
                json.dumps(dict(seed=a.seed, source=digest, **r)), file=out, flush=True
            )


if __name__ == "__main__":
    main()
