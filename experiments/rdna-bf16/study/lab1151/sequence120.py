"""Compare guarded Qwen4 projections over 120 weights per replay.

TP1 uses the checkpoint and real activation matrices by default. TP2 uses
generated per-rank operands. No collectives or other model work are timed.
"""

import argparse, itertools, json, random, statistics

import torch
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock
from integration import RDNAWorker, gdn
from integration.gdn_smoke import layer
from common import shape, PRIOR, RUNS
from checkpoint import loaded
from probe import control, capture
from lab1151.rdna_linear.ops import resolve
from graph_events import CLOCK, sample

MS = (*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512)
FAMILIES = {
    1: {"gdn": (109, 115, 24), "qsa": (110, 116, 24)},
    2: {"gdn": (119, 114, 93), "qsa": (118, 116, 93)},
}


def layers(tp, real):
    specs = FAMILIES[tp]
    matrices = {}
    if real:
        assert tp == 1
        for sid in {j for ids in specs.values() for j in ids}:
            matrices[sid] = iter(loaded(sid, "cuda"))

    def weight(sid):
        return next(matrices[sid]) if real else control(*shape(sid))[0]

    blocks = []
    for i in range(40):
        name = "qsa" if i % 4 == 3 else "gdn"
        q, b, w = [weight(sid) for sid in specs[name]]
        if name == "qsa":
            left = layer(q, tp, QKVParallelLinear)
            right = layer(b, 1, ReplicatedLinear)
        else:
            left, right = (layer(v, tp, MergedColumnParallelLinear) for v in (q, b))
        blocks.append((name, left, right, w))
    assert (
        len({v.data_ptr() for _, q, b, w in blocks for v in (q.weight, b.weight, w)})
        == 120
    )
    return blocks


def operands(blocks, m, real):
    result = []
    inputs = (
        load_file(str(RUNS / "stack_inputs" / (str(m) + ".safetensors")), device="cuda")
        if real
        else None
    )
    verified = []
    for i, (_, left, right, w) in enumerate(blocks):
        a, b = left.weight, right.weight
        x = a.new_empty(m, a.size(1))
        z = w.new_empty(m, w.size(1))
        if inputs is not None:
            x.copy_(inputs["before"][i])
            z.copy_(inputs["after"][i])
            idx = torch.arange(96, device=x.device)
            for t in (a, b, w):
                verified.append(
                    t[(idx * 107 + 5) % len(t), (idx * 307 + 71) % t.size(1)]
                )
        else:
            x.normal_()
            z.normal_()
        result.append((x, z))
    assert len({t.data_ptr() for pair in result for t in pair}) == 80
    if verified:
        assert torch.equal(inputs["samples"], torch.stack(verified))
    return result


def run(worker, ctx, evict, blocks, tp, m, real, seed, options):
    roles = FAMILIES[tp]
    acts = operands(blocks, m, real)
    single = worker._rdna_dispatch["vllm"]
    pair_routes = {k: worker._rdna_dispatch.get(k + "_pair") for k in roles}
    op = torch.ops.vllm.rocm_unquantized_gemm
    old = {}
    specs = {}
    expected = {}
    for ids in roles.values():
        for sid in ids:
            n, k = shape(sid)
            pitch = k + 64 if k % 1024 == 0 else k
            dim = m, n, k, pitch
            expected[sid] = dim
            tag = f"gfx1151/{m}/{n}/{k}/{pitch}"
            old[sid] = resolve(PRIOR[tag]) if tag in PRIOR else None
            specs[tag] = worker._specs.get(tag)
    pair_keys = {}
    for name, (a, b, _) in roles.items():
        _, n, k, s = expected[a]
        key = m, n, expected[b][1], k, s, s
        if pair_routes[name] is not None and key in pair_routes[name].graph:
            pair_keys[name] = key
            tag = "gfx1151/" + "/".join(map(str, key))
            specs[tag] = worker._specs[tag]

    methods = (
        ("a", "b", "independent", "prior", "worker")
        if not options.ablate
        else ("independent", "independent2", "gdn", "qsa", "worker")
    )

    def sequence(label):
        def one(sid, x, w):
            if label in ("a", "b"):
                return stock(x, w, None)
            if label == "prior":
                if old[sid] is None:
                    return stock(x, w, None)
                fn, cfg = old[sid]
                return fn(x, w, cfg)
            return op(x, w, None)

        result = []
        for (x, z), (name, q, b, w) in zip(acts, blocks, strict=True):
            a, small, out = roles[name]
            both = (
                gdn.project(x, q, b, family=name) if label in ("worker", name) else None
            )
            if both is None:
                both = one(a, x, q.weight), one(small, x, b.weight)
            result.extend(both)
            result.append(one(out, z, w))
        return result

    graphs = {}
    for label in methods:
        for dispatch in worker._rdna_dispatch.values():
            dispatch.captured.clear()
            dispatch.cold_misses.clear()
        with override_forward_context(ctx):
            graphs[label] = capture(lambda: sequence(label))
        assert not any(d.cold_misses for d in worker._rdna_dispatch.values())
        if label not in ("a", "b", "prior"):
            used = set(expected)
            for fam, (a, b, _) in roles.items():
                enabled = fam in pair_keys and label in ("worker", fam)
                d = pair_routes[fam]
                if enabled:
                    used.difference_update((a, b))
                assert (d.captured if d is not None else set()) == (
                    {pair_keys[fam]} if enabled else set()
                )
            assert single.captured == {expected[i] for i in used} & single.graph.keys()
    errors = {}
    first = graphs[methods[0]][1]
    for label, (g, ys) in graphs.items():
        assert len(ys) == 120
        for y in ys:
            assert y.is_contiguous() and y.dtype == torch.bfloat16
            y.fill_(float("nan"))
        g.replay()
        errs = []
        for a, b in zip(first, ys, strict=True):
            assert a.shape == b.shape
            errs.append(
                (a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12)
            )
        errors[label] = float(torch.stack(errs).max())
        assert errors[label] < 0.006, (m, tp, label, errors)
    order = list(itertools.permutations(methods))
    random.Random(seed + m).shuffle(order)
    samples = {method: [] for method in methods}
    for i, perm in enumerate(order[-2:] + order):
        for method in perm:
            evict.sum()
            us = sample(graphs[method][0], 1)
            if i >= 2:
                samples[method].append(us)
    print(
        tp,
        m,
        sorted(pair_keys),
        [round(statistics.median(samples[method]), 2) for method in methods],
        max(errors.values()),
    )
    return dict(
        tp=tp,
        m=m,
        seed=seed,
        actual=real,
        order=order,
        clock=CLOCK,
        samples=samples,
        errors=errors,
        specs=specs,
        pairs=sorted(pair_keys),
    )


@torch.inference_mode()
def main(args):
    real_worker = RDNAWorker()
    real_worker.device = torch.device("cuda", torch.cuda.current_device())
    config = VllmConfig()
    real_worker.vllm_config = config
    real_worker._specs = {}
    import integration

    for fname in ("routes", "gdn_pair_routes", "qsa_pair_routes"):
        path = integration._ROOT / "lab1151" / "rdna_linear" / (fname + ".json")
        if path.exists():
            real_worker._specs.update(json.loads(path.read_text()))
    with set_current_vllm_config(config), (RUNS / (args.tag + ".jsonl")).open("x") as f:
        real_worker.init_worker_extension()
        try:
            ctx = create_forward_context({}, config)
            evict = torch.zeros(64 << 20, device="cuda")
            for tp in [args.tp] if args.tp else ([2, 1] if args.reverse else [1, 2]):
                real = tp == 1 and not args.generated
                seed = args.seed + 10000 * tp
                torch.manual_seed(seed)
                blocks = layers(tp, real)
                for m in reversed(args.ms) if args.reverse else args.ms:
                    row = run(real_worker, ctx, evict, blocks, tp, m, real, seed, args)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                del blocks
                torch.cuda.empty_cache()
        finally:
            real_worker.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--generated", action="store_true")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--tp", type=int, choices=[1, 2])
    p.add_argument("--ms", type=lambda s: list(map(int, s.split(","))), default=MS)
    main(p.parse_args())
