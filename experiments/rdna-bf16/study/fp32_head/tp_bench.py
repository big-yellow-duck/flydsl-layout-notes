"""Two-rank Inkling 2 FP32 head audit, including the live vLLM collective.

Launch via torch.distributed.run with two processes on one host and both devices
visible. Run stock, the deployed gather-then-cap path and an experimental local
soft cap followed by the same collective. The alternative stays opt-in here.
"""

import argparse
import hashlib
import json
import os
import re
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.config import VllmConfig, ParallelConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    destroy_distributed_environment,
    get_world_group,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
)

import integration
from integration.bench_heads import ORDERS, result
from integration.inkling_logits import RDNAInklingLogits, TP2_ROWS
from .bench import prepare
from .search import SIZES


def exchange(obj):
    peers = [None, None]
    dist.all_gather_object(peers, obj, group=get_world_group().cpu_group)
    return peers


def timing(call, evict=None):
    if evict is not None:
        evict.sum()
        torch.cuda.synchronize()
        dist.barrier(group=get_world_group().cpu_group)
    start = time.perf_counter_ns()
    y = call()
    torch.cuda.synchronize()
    dt = (time.perf_counter_ns() - start) / 1000
    del y
    return dt


def compare(ref, out):
    if ref is None:
        assert out is None
        return {"rel_l2": 0.0, "changed_argmax": 0, "rows": 0}
    assert ref.shape == out.shape and ref.dtype == out.dtype == torch.float32
    error = float((ref - out).norm() / ref.norm())
    assert error < 2e-5, error
    return {
        "rel_l2": error,
        "changed_argmax": int((ref.argmax(-1) != out.argmax(-1)).sum()),
        "rows": len(out),
    }


def check_installed(sid, m, head, stock, active, worker, args):
    from integration.inkling_logits import TP2_STOCK

    rank = dist.get_rank()
    n, k = head.weight.shape
    arch = torch.cuda.get_device_properties(worker.device).gcnArchName.partition(":")[0]
    torch.manual_seed(args.seed + sid * 10000 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=worker.device)
    dist.broadcast(x, src=0, group=get_tp_group().device_group)
    dims = (m, n, k, k)
    expected = (
        "pre"
        if m in TP2_ROWS.get((arch, k), ())
        else "stock"
        if m in TP2_STOCK.get((arch, k), ()) or dims not in integration._logits_shapes
        else "post"
    )
    observed = []
    tables = {}

    def logged(op, label):
        def invoke(x, w, c):
            observed.append(label)
            return op(x, w, c)

        return invoke

    for name, label in [("logits", "post"), ("capped", "pre")]:
        table = worker._rdna_dispatch[name].eager
        if dims in table:
            op, cfg = table[dims]
            tables[name] = table[dims]
            table[dims] = logged(op, label), cfg
    try:
        a = stock(head, x)
        b = active(head, x)
        checks = exchange(dict(rank=rank, used=observed, **compare(a, b)))
        assert all(
            r["used"] == ([] if expected == "stock" else [expected]) for r in checks
        )
        if expected == "stock":
            assert torch.equal(a, b)
        return dict(id=sid, m=m, collective=expected, checks=checks, blocks={})
    finally:
        for name, saved in tables.items():
            worker._rdna_dispatch[name].eager[dims] = saved


def run_case(sid, m, head, stock, trial, worker, evict, args, early):
    rank = dist.get_rank()
    n, k = head.weight.shape
    dims = m, n, k, k
    seed = args.seed + sid * 10000 + m
    torch.manual_seed(seed)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=worker.device)
    dist.broadcast(x, src=0, group=get_tp_group().device_group)
    assert trial.use_all_gather == stock.use_all_gather
    expected = rank == 0 or stock.use_all_gather

    def base():
        return stock(head, x)

    def after():
        return trial(head, x)

    def before():
        if early is not None:
            return early(head, x)
        local = trial(head, x, skip_gather=True)
        joined = trial._gather_logits(local)
        return None if joined is None else joined[..., : trial.org_vocab_size]

    def operator(d, sh):
        if d is None:
            return None
        entry = d.eager.get(sh)
        return entry[1] if entry else None

    raw = operator(worker._rdna_dispatch.get("logits"), dims)
    fused = operator(worker._rdna_dispatch.get("capped"), dims)
    if early is not None:
        assert (m in early._tp_rows) == bool(fused)
    reached = []
    if fused:
        table = worker._rdna_dispatch["capped"].eager
        op, cfg = table[dims]

        def mark(a, b, c):
            reached.append(True)
            return op(a, b, c)

        table[dims] = mark, cfg
    try:
        a = base()
        b = after()
        assert not reached
        c = before()
        assert len(reached) == int(bool(fused))
        assert (a is not None) == expected
        if expected:
            assert a.shape == (m, 2 * n)
        checks = exchange(dict(post=compare(a, b), pre=compare(a, c)))
        del a, b, c
    finally:
        if fused:
            table[dims] = op, cfg
    # Both tensors are rank local and the last 11 TP2 rows are treated as
    # padding only in this extra correctness case.
    processors = (stock, trial, early) if early is not None else (stock, trial)
    for p in processors:
        p.org_vocab_size = 2 * n - 11
    a = base()
    c = before()
    if expected:
        assert a.shape == (m, 2 * n - 11)
    compare(a, c)
    del a, c
    for p in processors:
        p.org_vocab_size = 2 * n
    if early is not None and fused:
        # Deliberately make the local fast path unavailable on one rank.
        # Both halves of the full vocabulary still need exactly one cap.
        bias = torch.randn(n, device=x.device, dtype=x.dtype) if rank == 0 else None
        compare(
            stock(head, x, embedding_bias=bias), early(head, x, embedding_bias=bias)
        )
        shifted = (
            torch.empty(m * k + 1, device=x.device, dtype=x.dtype)[1:]
            .view_as(x)
            .copy_(x)
            if rank == 1
            else x
        )
        compare(stock(head, shifted), early(head, shifted))
    cells = {"stock_vs_after": (base, after)}
    if fused:
        cells["stock_vs_before"] = (base, before)
        cells["after_vs_before"] = (after, before)
    output = {}
    for name, (left, right) in cells.items():
        values = {"evicted": [[], [], []], "repeated": [[], [], []]}
        for r in range(-2, args.rounds):
            x.normal_()
            dist.broadcast(x, src=0, group=get_tp_group().device_group)
            for idx in ORDERS[r % len(ORDERS)]:
                fn = right if idx == 2 else left
                first = timing(fn, evict)
                again = timing(fn)
                if r >= 0:
                    values["evicted"][idx].append(first)
                    values["repeated"][idx].append(again)
        ranks = exchange(values)
        critical = {
            cond: [
                [max(pair) for pair in zip(i, j)]
                for i, j in zip(ranks[0][cond], ranks[1][cond])
            ]
            for cond in values
        }
        verdict = result(critical["evicted"], critical["repeated"])
        output[name] = dict(
            ranks=ranks,
            summary=verdict,
            passed=all(s["pass"] for s in verdict.values()),
        )
    return dict(
        id=sid,
        m=m,
        n=n,
        k=k,
        collective="all_gather" if trial.use_all_gather else "gather",
        raw=str(raw),
        fused=str(fused),
        checks=checks,
        blocks=output,
    )


def benchmark(args, worker):
    rank = dist.get_rank()
    props = torch.cuda.get_device_properties(worker.device)
    arch = props.gcnArchName.split(":")[0]
    assert arch in ("gfx1100", "gfx1201")
    topology = exchange(
        dict(
            rank=rank,
            device=str(props),
            arch=arch,
            bus=[
                int(re.search(rf"pci_{field}_id=(\d+)", str(props))[1])
                for field in ("domain", "bus", "device")
            ],
        )
    )
    assert (
        topology[0]["arch"] == topology[1]["arch"]
        and topology[0]["bus"] != topology[1]["bus"]
    )

    def digest(table):
        p = (
            Path(integration.__file__).resolve().parents[1]
            / ("lab" + arch[3:])
            / "rdna_linear"
            / (table + "_eager_routes.json")
        )
        return hashlib.sha256(p.read_bytes()).hexdigest()

    metadata = dict(
        arch=arch,
        ranks=topology,
        rounds=args.rounds,
        seed=args.seed,
        reverse=args.reverse,
        hashes={k: digest(k) for k in ("logits", "capped")},
    )
    if args.guarded:
        metadata["guarded"] = True
    if args.active:
        metadata["active"] = True
    assert all(v == metadata for v in exchange(metadata))
    worker.init_worker_extension()
    assert "capped" in worker._rdna_dispatch and "logits" in worker._rdna_dispatch
    evict = torch.randn(64 << 20, device=worker.device)
    done = set()
    if args.out.exists():
        for item in map(json.loads, args.out.read_text().splitlines()):
            assert item["metadata"] == metadata
            done.add((item["id"], item["m"]))
    assert all(done == x for x in exchange(done))
    for sid in sorted(args.ids, reverse=args.reverse):
        assert sid in (127, 142)
        n, k = SIZES[sid]
        head, stock, trial = prepare(sid, args.seed + rank * 193931)
        head.tp_size = 2
        for p in (stock, trial):
            p.vocab_size = p.org_vocab_size = 2 * n
        early = None
        if args.guarded:
            early = RDNAInklingLogits(2 * n, soft_cap=30.0)
            early.head_dtype = torch.float32
            proposed = tuple(
                sorted(d[0] for d in integration._capped_shapes if d[1:] == (n, k, k))
            )
            pc = worker.vllm_config.parallel_config
            assert early.use_all_gather
            with patch.dict(TP2_ROWS, {(arch, k): proposed if rank == 0 else ()}):
                early.configure_tp(head, pc)
                assert not early._tp_rows
            with patch.dict(TP2_ROWS, {(arch, k): proposed}):
                early.configure_tp(head, pc)
                assert early._tp_rows == set(proposed)
            if args.active:
                early.configure_tp(head, pc)
                assert early._tp_rows == set(TP2_ROWS.get((arch, k), ()))
            print("Agreed", rank, sid, sorted(early._tp_rows), flush=True)
        for m in sorted(args.ms, reverse=args.reverse):
            if (sid, m) in done:
                continue
            if args.active:
                row = check_installed(sid, m, head, stock, early, worker, args)
            else:
                row = run_case(sid, m, head, stock, trial, worker, evict, args, early)
            if rank == 0:
                with args.out.open("a") as f:
                    print(
                        json.dumps(dict(metadata=metadata, **row), allow_nan=False),
                        file=f,
                    )
                print(
                    "TP",
                    sid,
                    m,
                    row["collective"],
                    {
                        name: round(b["summary"]["evicted"]["min_saved_pct"], 2)
                        for name, b in row["blocks"].items()
                    },
                    flush=True,
                )
        del head, stock, trial


def integers(v):
    return [int(x) for x in v.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--ids", type=integers, default=[127, 142])
    parser.add_argument("--ms", type=integers, default=[1, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=247176)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument(
        "--active",
        action="store_true",
        help="Audit the installed worker selection on both ranks without tuning",
    )
    args = parser.parse_args()
    if args.active:
        args.guarded = True
    assert args.rounds >= 6 and args.rounds % 6 == 0
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    assert (
        int(os.environ["WORLD_SIZE"]) == 2
        and rank == local
        and torch.cuda.device_count() == 2
    )
    torch.cuda.set_device(local)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            disable_custom_all_reduce=True,
            worker_extension_cls="integration.RDNAWorker" if args.guarded else "",
        )
    )
    worker = integration.RDNAWorker()
    worker.device = torch.device("cuda", local)
    worker.vllm_config = config
    with set_current_vllm_config(config), torch.no_grad():
        set_custom_all_reduce(False)
        init_distributed_environment(
            2, rank, "env://", local, "nccl", timeout=timedelta(seconds=240)
        )
        try:
            initialize_model_parallel(tensor_model_parallel_size=2, backend="nccl")
            with torch.cuda.stream(torch.cuda.Stream(device=worker.device)):
                benchmark(args, worker)
                torch.cuda.synchronize()
        finally:
            worker.destroy_worker_extension()
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
