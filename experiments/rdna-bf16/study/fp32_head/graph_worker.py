"""Check registered Inkling graph routes including FP32, cap and fallback."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config
import integration
from .bench import prepare
from .graphs import capture, relative
from .search import SIZES, ROWS


def check_case(m, head, stock, processor, logits, capped, *, full_first):
    n, k = head.weight.shape
    dims = (m, n, k, k)
    head.tp_size = 2 if n == 100512 else 1
    skip = head.tp_size == 2
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    activated = bool(capped and dims in capped.graph)
    raw = bool(logits and dims in logits.graph)
    result = {
        "m": m,
        "n": n,
        "k": k,
        "logits": raw,
        "capped": activated,
        "skip_gather": skip,
    }
    for complete in (full_first, not full_first):
        if complete:

            def call(p):
                return p(head, x, skip_gather=skip)

            name = "complete"
            target = "capped" if activated else "logits" if raw else None
        else:

            def call(p):
                return p._apply_head(head, x, None)

            name = "raw"
            target = "logits" if raw else None
        for d in (logits, capped):
            if d is not None:
                d.captured.clear()
                d.ready.discard(dims)
        graph, y = capture(lambda: call(processor))
        actual = [
            s
            for s, d in (("logits", logits), ("capped", capped))
            if d is not None and d.captured
        ]
        assert actual == ([target] if target else []), (dims, actual, target)
        for d in (logits, capped):
            assert d is None or not d.cold_misses
        x.normal_()
        y.fill_(float("nan"))
        graph.replay()
        ref = call(stock)
        assert y.shape == ref.shape == (m, n) and ref.dtype == y.dtype == torch.float32
        rel = relative(ref, y)
        assert rel < 2e-5 and (target or torch.equal(ref, y)), (dims, name, rel)
        result[name + "_rel"] = rel
        result[name + "_argmax"] = int((ref.argmax(1) != y.argmax(1)).sum())
        del graph, y, ref
    return result


def run(args):
    worker = integration.RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.device = torch.device("cuda", 0)
    with (
        torch.inference_mode(),
        set_current_vllm_config(worker.vllm_config),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        worker.init_worker_extension()
        try:
            logits = worker._rdna_dispatch.get("logits")
            capped = worker._rdna_dispatch.get("capped")
            assert logits is not None or capped is not None
            visited = set()
            with args.out.open("x") as f:
                for sid, (n, k) in SIZES.items():
                    head, stock, trial = prepare(sid, args.seed)
                    for m in (*ROWS, 9):
                        row = check_case(
                            m,
                            head,
                            stock,
                            trial,
                            logits,
                            capped,
                            full_first=not args.reverse,
                        )
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
                        visited.add((m, n, k, k))
                    del head, stock, trial
            for src, d in (("logits", logits), ("capped", capped)):
                if d is not None:
                    assert visited >= d.graph.keys() and not d.cold_misses
                    print(src, len(d.graph), "verified", flush=True)
        finally:
            worker.destroy_worker_extension()
    assert not integration._direct_ops and not integration._head_graphs


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--seed", type=int, default=599171)
    torch.set_num_threads(1)
    run(p.parse_args())
