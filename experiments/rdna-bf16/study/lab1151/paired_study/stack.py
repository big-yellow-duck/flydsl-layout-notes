"""Graph replay of 40 Qwen4 BF16 projection triples, in decoder order.

Each triple reads the recorded input to a GDN or QSA pair, then the recorded
attention output for o_proj. No unrelated kernels, attention or communication
are included. TP2 is a local sharded view, never a second GPU.
"""

import argparse
import hashlib
import itertools
import json
import os
import random
from pathlib import Path
from statistics import median

import integration
import torch
from integration import RDNAWorker, gdn
from integration.backend import try_pair
from integration.gdn_smoke import layer
from lab1100.capture_stack import SIDS, shard, source_ids
from lab1100.telemetry import Telemetry
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock

import graph_events
from checkpoint import loaded
from probe import capture, control

ROOT = Path(__file__).resolve().parents[1] / "runs"
PAYLOAD = ROOT / "dec31/bf16"
METHODS = ("stock", "repeat", "single", "paired")
FAMILIES = ("gdn", "qsa")
PERMUTATIONS = list(itertools.permutations(METHODS))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_checkpoint():
    originals = {sid: iter(loaded(sid, "cuda")) for sid in SIDS}
    values = [tuple(next(originals[sid]) for sid in source_ids(i)) for i in range(40)]
    assert all(next(it, None) is None for it in originals.values())
    idx = torch.arange(96, device="cuda")
    probes = torch.stack(
        [
            w[(idx * 107 + 5) % len(w), (idx * 307 + 71) % w.size(1)]
            for group in values
            for w in group
        ]
    ).cpu()
    assert probes.shape == (120, 96)
    return values, probes


def build_layers(source, tp, rank):
    layers = []
    for i, group in enumerate(source):
        family = "qsa" if i % 4 == 3 else "gdn"
        calls = []
        for sid, original in zip(source_ids(i), group, strict=True):
            matrix = shard(original, sid, rank) if tp == 2 else original
            w, fn = control(*matrix.shape)
            assert w.stride() == (matrix.size(1) + 64, 1)
            w.copy_(matrix)
            assert torch.equal(w, matrix)
            calls.append((w, fn))
        main, aux, out = calls
        if family == "qsa":
            left = layer(main[0], tp, QKVParallelLinear)
            right = layer(aux[0], 1, ReplicatedLinear)
        else:
            left, right = (
                layer(w, tp, MergedColumnParallelLinear) for w, _ in (main, aux)
            )
        assert all(gdn._plain(t, type(t)) for t in (left, right))
        layers.append((family, main, aux, out, left, right))
    assert len({w.data_ptr() for item in layers for w, _ in item[1:4]}) == 120
    return layers


def inputs(m, tp, rank, probes, manifest, acts):
    row = manifest[m]
    assert row["qsa_bf16"][str(m)] == 10
    path = PAYLOAD / "stack_inputs" / f"{m}.safetensors"
    assert sha(path) == row["sha256"]["stack_inputs"]
    data = load_file(str(path))
    assert torch.equal(data["samples"], probes)
    assert data["before"].shape == (40, m, 2048) and data["after"].shape == (
        40,
        m,
        4096,
    )
    for j, (x, z) in enumerate(acts):
        x0, z0 = data["before"][j], data["after"][j]
        if tp == 2:
            z0 = z0.chunk(2, dim=1)[rank]
        assert x0.dtype == z0.dtype == torch.bfloat16
        x.copy_(x0)
        z.copy_(z0)
        assert torch.equal(x.cpu(), x0) and torch.equal(z.cpu(), z0)
    return row["sha256"]["stack_inputs"]


def layout(m, entry):
    w = entry[0]
    return m, *w.shape, w.stride(0)


def pair_shape(m, main, aux):
    q, b = main[0], aux[0]
    return m, len(q), len(b), q.size(1), q.stride(0), b.stride(0)


def collect(worker, ctx, layers, acts, m):
    dispatch = worker._rdna_dispatch
    single = dispatch["vllm"]
    shapes = {fam: pair_shape(m, q, b) for fam, q, b, *_ in layers}
    routes = {}
    for fam, dims in shapes.items():
        ds = dispatch.get(fam + "_pair")
        routes[fam] = ds is not None and dims in ds.graph

    def sequence(label):
        outputs = []

        def one(wfn, x):
            return stock(x, wfn[0], None) if label in ("stock", "repeat") else wfn[1](x)

        for (x, z), (fam, q, b, out, left, right) in zip(acts, layers, strict=True):
            both = try_pair(x, left, right, family=fam) if label == "paired" else None
            if both is None:
                both = (one(q, x), one(b, x))
            outputs.extend(both)
            outputs.append(one(out, z))
        return tuple(outputs)

    graphs = {}
    for label in METHODS:
        for ds in dispatch.values():
            ds.captured.clear()
            ds.cold_misses.clear()
        with override_forward_context(ctx):
            graphs[label] = capture(lambda label=label: sequence(label))
        assert all(not ds.cold_misses for ds in dispatch.values())
        expected = set()
        if label in ("single", "paired"):
            for fam, q, b, out, *_ in layers:
                expected.add(layout(m, out))
                if label == "single" or not routes[fam]:
                    expected.update((layout(m, q), layout(m, b)))
        assert single.captured == expected & single.graph.keys(), (
            m,
            label,
            single.captured,
            expected,
        )
        for fam, dims in shapes.items():
            ds = dispatch.get(fam + "_pair")
            wanted = {dims} if label == "paired" and routes[fam] else set()
            assert (ds.captured if ds else set()) == wanted
    keys = {f: "gfx1151/" + "/".join(map(str, dims)) for f, dims in shapes.items()}
    return graphs, routes, keys


def checks(graphs, layers, acts, routes, keys, exact, m):
    for g, ys in graphs.values():
        assert len(ys) == 120
        for y in ys:
            assert y.is_contiguous() and y.dtype == torch.bfloat16
            y.fill_(float("nan"))
        g.replay()

    def mismatch(a, b):
        return (a.view(torch.int16) != b.view(torch.int16)).sum()

    errors = {k: [] for k in METHODS}
    fp32 = {k: [] for k in METHODS}
    differences = {k: [] for k in METHODS}
    invariant = []
    for j, (rec, (x, z)) in enumerate(zip(layers, acts, strict=True)):
        fam = rec[0]
        for idx, ((w, _), a) in enumerate(zip(rec[1:4], (x, x, z), strict=True)):
            pos = j * 3 + idx
            cols = torch.linspace(
                0, len(w) - 1, min(96, len(w)), device=x.device
            ).long()
            fp = a.float() @ w.index_select(0, cols).float().T
            ref = graphs["stock"][1][pos]
            assert ref.shape == (m, len(w))
            base = ref.float()
            for name, (_, ys) in graphs.items():
                y = ys[pos]
                assert y.shape == ref.shape
                errors[name].append((y.float() - base).norm() / base.norm())
                sample = y.index_select(1, cols).float()
                fp32[name].append((sample - fp).norm() / fp.norm())
                differences[name].append(mismatch(y, ref))
            actual = graphs["paired"][1][pos]
            if idx == 2 or not routes[fam]:
                invariant.append(mismatch(actual, graphs["single"][1][pos]))
            elif m <= 8 or keys[fam] in exact:
                invariant.append(mismatch(actual, ref))
    assert int(torch.stack(invariant).sum()) == 0

    def maxima(items):
        return {k: float(torch.stack(v).max()) for k, v in items.items()}

    l2, ref = maxima(errors), maxima(fp32)
    assert all(0 <= v < 0.006 for v in l2.values()), l2
    assert all(0 <= v < 0.003 for v in ref.values()), ref
    bits = {k: torch.stack(v).view(40, 3).tolist() for k, v in differences.items()}
    assert not any(map(any, bits["repeat"]))
    for g, ys in graphs.values():
        copies = [y.clone() for y in ys]
        for y in ys:
            y.fill_(float("nan"))
        g.replay()
        assert (
            int(
                torch.stack(
                    [mismatch(a, b) for a, b in zip(ys, copies, strict=True)]
                ).sum()
            )
            == 0
        )
    return {"bits": bits, "max_rel_l2": l2, "max_fp32_sample": ref}


def one(worker, ctx, layers, probes, manifest, exact, evict, m, tp, rank, seed):
    seed = seed + 100003 * rank + tp * 10000 + m
    torch.manual_seed(seed)
    acts = [
        tuple(
            torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            for k in (2048, 4096 // tp)
        )
        for _ in layers
    ]
    assert len({a.data_ptr() for p in acts for a in p}) == 80
    graphs, routes, keys = collect(worker, ctx, layers, acts, m)
    digest = inputs(m, tp, rank, probes, manifest, acts)
    quality = checks(graphs, layers, acts, routes, keys, exact, m)
    orders = PERMUTATIONS.copy()
    random.Random(seed).shuffle(orders)
    times = {method: [] for method in METHODS}
    for i in range(-2, len(orders)):
        for label in orders[i]:
            evict.sum()
            us = graph_events.sample(graphs[label][0], 1)
            if i >= 0:
                times[label].append(us)
    print(
        tp, rank, m, routes, *(round(median(t), 2) for t in times.values()), flush=True
    )
    return dict(
        tp=tp,
        rank=rank,
        m=m,
        seed=seed,
        routes=routes,
        keys=keys,
        inputs_sha256=digest,
        orders=orders,
        times=times,
        **quality,
    )


@torch.inference_mode()
def run(args):
    bundle = Path(os.environ["RDNA_PACKAGE"]).resolve()
    assert integration._ROOT == bundle and os.environ["KV_DTYPE"] == "bfloat16"
    info = torch.cuda.get_device_properties(0)
    assert info.gcnArchName.split(":")[0] == "gfx1151"
    thermal = Telemetry(info)
    cfg, *rows = map(json.loads, (PAYLOAD / "capture.jsonl").read_text().splitlines())
    assert (
        cfg["kv"] == "bfloat16" and cfg["model"] == Path(os.environ["MODEL_PATH"]).name
    )
    manifest = {r["m"]: r for r in rows if "stack_inputs" in r["sha256"]}
    exact = set()
    active = {1: set(), 2: set()}
    for fam in FAMILIES:
        name = fam + "_pair_routes"
        entries = json.loads(
            (bundle / "lab1151/rdna_linear" / (name + ".json")).read_text()
        )
        native = json.loads((bundle.parent / (name + "_exact.json")).read_text())
        assert all(entries[k] == s for k, s in native.items())
        exact.update(native)
        for k in entries:
            _, m, n, *_ = k.split("/")
            active[2 if int(n) < 9000 else 1].add(int(m))
    chosen = {
        tp: sorted(set(args.ms) if args.ms else widths | {1, 8})
        for tp, widths in active.items()
    }
    hashes = {
        p.name: sha(p)
        for p in (Path(__file__), Path(graph_events.__file__), bundle / "SHA256SUMS")
    }
    worker = RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.device = torch.device("cuda", 0)
    with set_current_vllm_config(worker.vllm_config), args.out.open("x") as out:
        worker.init_worker_extension()
        try:
            matrices, probes = read_checkpoint()
            ctx = create_forward_context({}, worker.vllm_config)
            evict = torch.zeros(64 << 20, device="cuda")
            for rank in args.ranks:
                for tp in (2, 1) if rank else (1, 2):
                    layers = build_layers(matrices, tp, rank)
                    for m in reversed(chosen[tp]) if rank else chosen[tp]:
                        temp = thermal.check()
                        r = one(
                            worker,
                            ctx,
                            layers,
                            probes,
                            manifest,
                            exact,
                            evict,
                            m,
                            tp,
                            rank,
                            args.seed,
                        )
                        print(
                            json.dumps(
                                dict(
                                    clock=graph_events.CLOCK,
                                    sources=hashes,
                                    thermal=temp,
                                    **r,
                                ),
                                allow_nan=False,
                            ),
                            file=out,
                            flush=True,
                        )
                    del layers
                    torch.cuda.empty_cache()
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=6779213)
    p.add_argument("--ms", type=int, nargs="+")
    p.add_argument("--ranks", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    run(p.parse_args())
