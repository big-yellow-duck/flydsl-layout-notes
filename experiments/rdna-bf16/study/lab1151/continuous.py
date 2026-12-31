"""Observe actual head widths with a continuously shrinking in-process batch.

The first request leaves after the prefill, the second one step later, etc.
All hardware profiling is outside the timing study.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.sample.sampler import Sampler
from integration import Dispatcher
from model_factory import build
from request_ids import public_ids

ROOT = Path(__file__).resolve().parent / "runs"


def run(args):
    selector = os.getenv("ENABLE_SELECTOR") == "1"
    limit = args.max_requests
    n = args.prompt_tokens
    assert args.resident_batch or n == 32 and args.resident_mib == 7168
    llm = build(
        selector,
        max_num_seqs=limit,
        resident_batch=args.resident_batch,
        resident_tokens=max(256, n * limit),
        resident_mib=args.resident_mib,
    )
    root = ROOT / args.tag
    root.mkdir(exist_ok=True)
    engine = llm.llm_engine
    prof = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")

    def state(s):
        if selector:
            (worker,) = llm.collective_rpc("rdna_dispatch_state")
            assert worker["vllm"]["captured"] and all(
                not v["missed"] for v in worker.values()
            )
            (root / f"dispatch_{s}.json").write_text(
                json.dumps(worker, indent=2) + "\n"
            )

    prompts = [
        dict(prompt_token_ids=[(101 + 197 * i + 7 * t) % 18000 + 32 for t in range(n)])
        for i in range(limit)
    ]
    params = [
        SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=i + 1,
            output_kind=RequestOutputKind.FINAL_ONLY,
            detokenize=False,
        )
        for i in range(limit)
    ]
    assert llm.reset_prefix_cache()
    state("loaded")
    ids = list(llm.enqueue(prompts, params, use_tqdm=False))
    public = public_ids(engine, ids)
    assert len(public) == limit
    entries = []
    returned = {}
    dispatch = model_runner.dispatch_cg_and_sync_dp
    sample = Sampler.__call__
    project = Dispatcher.__call__

    def observe(manager, num_reqs, num_tokens, uniform, *a, **kw):
        result = dispatch(manager, num_reqs, num_tokens, uniform, *a, **kw)
        desc, _ = result
        current["decisions"].append(
            dict(
                req=num_reqs,
                scheduled=num_tokens,
                mode=desc.cg_mode.name,
                rows=desc.num_tokens,
                padded=desc.num_reqs,
            )
        )
        return result

    def logits(sampler, raw, batch):
        current["samples"].append([int(batch.num_reqs), *map(int, raw.shape)])
        for key, pos in zip(
            batch.req_ids, batch.positions[batch.logits_indices].tolist(), strict=True
        ):
            (logical,) = [
                j for j, r in enumerate(ids) if key == r or key.startswith(r + "-")
            ]
            current["positions"].append([logical, pos - (n - 1)])
        return sample(sampler, raw, batch)

    def head(callback, x, w, bias=None):
        if w.ndim == 2 and w.size(0) == 248320:
            key = x.size(0), w.size(0), w.size(1), w.stride(0)
            current["head"].append(
                dict(
                    m=key[0],
                    pitch=key[3],
                    selected=key in callback.eager,
                    capturing=callback.capturing(),
                    bias=bias is not None,
                )
            )
        return project(callback, x, w, bias)

    with (
        patch.object(model_runner, "dispatch_cg_and_sync_dp", observe),
        patch.object(Sampler, "__call__", logits),
        patch.object(Dispatcher, "__call__", head),
    ):
        torch.cuda.synchronize()
        prof.roctxProfilerResume(0)
        try:
            while engine.has_unfinished_requests():
                i = len(entries)
                assert i <= (3 * limit if args.mixed else limit + 3), (i, limit)
                label = f"shrink_{i:03d}"
                current = dict(
                    tag=label, step=i, decisions=[], samples=[], head=[], positions=[]
                )
                prof.roctxRangePushA(label.encode())
                outputs = engine.step()
                torch.cuda.synchronize()
                prof.roctxRangePop()
                entries.append(current)
                for resp in outputs:
                    if resp.finished:
                        assert resp.request_id not in returned
                        returned[resp.request_id] = list(resp.outputs[0].token_ids)
                print(
                    label,
                    current["decisions"],
                    current["samples"],
                    current["head"],
                    flush=True,
                )
        finally:
            prof.roctxProfilerPause(0)
    state("done")
    assert set(returned) == set(public)
    ordered = [returned[k] for k in public]
    assert list(map(len, ordered)) == list(range(1, limit + 1))
    records = [s for r in entries for s in r["samples"]]
    data = dict(
        selector=selector,
        limit=limit,
        steps=entries,
        tokens=ordered,
        mixed=args.mixed,
        resident=args.resident_batch,
        prompt_tokens=n,
        kv_mib=args.resident_mib if args.resident_batch else 4096,
    )
    (root / "observed.json").write_text(json.dumps(data, indent=2) + "\n")
    assert sorted(p for r in entries for p in r["positions"]) == [
        [i, j] for i in range(limit) for j in range(i + 1)
    ]
    if not args.mixed:
        assert records == [[m, m, 248320] for m in range(limit, 0, -1)], records
    if selector:
        assert sum(len(r["head"]) for r in entries) == len(records)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("--max-requests", type=int, choices=[8, 16, 32, 64], default=64)
    ap.add_argument("--prompt-tokens", type=int, choices=(4, 8, 16, 32), default=32)
    ap.add_argument(
        "--resident-mib", type=int, choices=(6400, 6528, 6656, 6912, 7168), default=7168
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--mixed",
        action="store_true",
        help="Allow the P0 cache budget to limit admission",
    )
    group.add_argument(
        "--resident-batch",
        action="store_true",
        help="Reserve a larger KV cache with a 256-token limit for 64 short requests",
    )
    with torch.inference_mode():
        run(ap.parse_args())
