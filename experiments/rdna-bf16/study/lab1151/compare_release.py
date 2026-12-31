"""Compare APU graph banks against the last release in a single vLLM instance.

All policies share stock prefill, attention, noncaptured projections and
fixed histories. The second capture for each policy checks repeatability
outside timed samples. Capture and replay hooks are confined to this lab.
"""

import argparse
import contextlib
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import integration
import torch
from lab1151.rdna_linear import ops
from vllm.models.qwen4_exp.amd.ops import qsa

import graph_dual
import piecewise
from graph_dual import ARMS, ROOT, Session, cg

BASE = ROOT / "runs/dec31/controls/rdna-bf16"
BEFORE = BASE / "lab1151/rdna_linear/routes.json"
BANKS = (*ARMS, "independent2", "worker2")


def prior():
    records = json.loads(BEFORE.read_bytes())
    assert len(records) == 402
    return {
        tuple(map(int, k.split("/")[1:])): ops.resolve(v) for k, v in records.items()
    }


def raw_sha(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Control:
    """Isolate the captured projections while leaving the serving model intact."""

    def __init__(self, args):
        super().__init__(args)
        self.arms = BANKS
        self.current_capture = None
        self.old = prior()
        self.states = {}
        self.attention = Counter()
        self.trace = Path(str(ROOT / "runs" / self.args.tag) + ".release.json")
        assert not self.trace.exists()
        assert Path(os.environ["RDNA_PACKAGE"]).resolve() == integration._ROOT.resolve()
        assert Path(ops.__file__).resolve().is_relative_to(integration._ROOT)
        assert os.environ["KV_DTYPE"] == "bfloat16"

    def policy(self, arm, name, graph):
        if arm in ("common", "stock", "repeat"):
            return {}
        if arm in ("independent", "independent2"):
            if self.args.comparator == "release":
                return self.old if name == "vllm" else {}
            return {} if name in self.args.exclude else graph
        if arm in ("worker", "worker2"):
            return graph
        raise ValueError(arm)

    def complete(self):
        if self.current_capture is None:
            return
        results = {}
        for name, (op, _, _) in self.dispatch.items():
            assert not op.cold_misses, (self.current_capture, name, op.cold_misses)
            assert op.captured <= op.ready and op.captured <= set(op.graph)
            results[name] = {
                "captured": sorted(op.captured),
                "ready": sorted(op.ready),
                "plans": len(op.graph),
            }
            if name == "shared_mlp":
                results[name]["stages"] = [
                    (shape, up is not None, down is not None)
                    for shape, (up, down) in sorted(op.graph.items())
                    if shape in op.captured
                ]
        assert self.current_capture not in self.states
        self.states[self.current_capture] = {
            "ops": results,
            "qsa": dict(self.attention),
        }
        print(
            "release capture",
            self.current_capture,
            {n: len(v["captured"]) for n, v in results.items()},
            dict(self.attention),
            flush=True,
        )
        self.current_capture = None
        self.attention.clear()

    def enable(self, arm):
        self.complete()
        if set(self.bank) == {"common", *self.arms}:
            # Any noncaptured launches, including logits and output handling,
            # are identical between arms. Only vLLM's replay maps change.
            for op, _, _ in self.dispatch.values():
                op.graph = {}
                op.eager = {}
            return
        self.current_capture = arm
        for name, (op, graph, _) in self.dispatch.items():
            op.ready.clear()
            op.captured.clear()
            op.cold_misses.clear()
            op.graph = self.policy(arm, name, graph)
            op.eager = {}

    @contextlib.contextmanager
    def install(self):
        qsa_call = qsa.qsa_sparse_paged_attention
        capture = cg.CudaGraphManager.capture

        def inspect(q, k_cache, v_cache, *args, **kw):
            assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
            if (
                self.current_capture is not None
                and torch.cuda.is_current_stream_capturing()
            ):
                self.attention[len(q)] += 1
            return qsa_call(q, k_cache, v_cache, *args, **kw)

        def original(manager, *args, **kwargs):
            if (
                self.manager is None
                and isinstance(manager, cg.ModelCudaGraphManager)
                and manager._max_full_descs_to_capture is None
            ):
                self.enable("common")
            return capture(manager, *args, **kwargs)

        try:
            with (
                patch.object(cg.CudaGraphManager, "capture", original),
                patch.object(qsa, "qsa_sparse_paged_attention", inspect),
                super().install(),
            ):
                yield
        finally:
            if hasattr(self, "llm"):
                self.llm.llm_engine.engine_core.shutdown()

    def prepare(self):
        with patch.object(piecewise, "ARMS", self.arms):
            super().prepare()
        self.complete()
        cfg = self.llm.llm_engine.vllm_config
        assert cfg.model_config.dtype == torch.bfloat16
        assert cfg.cache_config.cache_dtype == "bfloat16"
        assert set(self.states) == {"common", *self.arms}
        for first, second in (
            ("stock", "repeat"),
            ("independent", "independent2"),
            ("worker", "worker2"),
        ):
            assert self.states[first] == self.states[second], (
                first,
                second,
                self.states[first],
                self.states[second],
            )
        assert all(not r["captured"] for r in self.states["stock"]["ops"].values())
        for name in self.args.require:
            assert self.states["worker"]["ops"][name]["captured"], name
        if self.args.mode == "full":
            for arm in self.arms:
                assert set(self.capture_rows.values()) <= set(
                    self.states[arm]["qsa"]
                ), self.states[arm]
        root = integration._ROOT
        self.receipt = {
            "model": Path(os.environ["MODEL_PATH"]).name,
            "dtype": str(cfg.model_config.dtype),
            "kv": str(cfg.cache_config.cache_dtype),
            "graph_mode": str(cfg.compilation_config.cudagraph_mode),
            "breakable": bool(self.manager.use_breakable_cg),
            "clock": (
                "hip_event_per_replay"
                if self.args.mode == "full"
                else "hip_event_per_segment"
            ),
            "arch": torch.cuda.get_device_properties(0).gcnArchName.split(":")[0],
            "package": str(root),
            "manifest": hash_file(root / "SHA256SUMS"),
            "capture_sizes": list(cfg.compilation_config.cudagraph_capture_sizes),
            "warmup_once": os.getenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "0"),
            "routes": {
                f.name: hash_file(f)
                for f in (root / "lab1151/rdna_linear").glob("*routes.json")
            },
            "before": hash_file(BEFORE),
            "sources": {
                Path(f).name: hash_file(Path(f))
                for f in (
                    __file__,
                    graph_dual.__file__,
                    piecewise.__file__,
                    integration.__file__,
                    ops.__file__,
                )
            },
            "state": self.states,
            "options": vars(self.args),
            "matched_prefill": "common" if self.args.mode == "full" else None,
            "rows": self.capture_rows,
            "checks": [],
        }
        self.save()

    def save(self):
        temp = self.trace.with_suffix(".tmp")
        temp.write_text(json.dumps(self.receipt, indent=2) + "\n")
        temp.replace(self.trace)

    def check_repeats(self):
        full = self.args.mode == "full"
        for size in self.args.batches if full else self.args.rows:
            if full:
                _, tokens, base = self.request("stock", size, diagnostic=True)
            else:
                _, base = self.request(size, "stock", True)
            ref = raw_sha(base)
            for first, second in (
                ("stock", "repeat"),
                ("independent", "independent2"),
                ("worker", "worker2"),
            ):
                receipts = []
                for key in (first, first, second):
                    if full:
                        _, _, raw = self.request(key, size, tokens, diagnostic=True)
                        assert raw_sha(raw[0]) == raw_sha(base[0])
                    else:
                        _, raw = self.request(size, key, True)
                    receipts.append(raw_sha(raw))
                assert len(set(receipts)) == 1, (size, first, receipts)
                assert first != "stock" or receipts[0] == ref
                info = {
                    "size": size,
                    "arm": first,
                    "digest": receipts[0],
                    "replays": receipts,
                    "stock": ref,
                    "total": raw.numel(),
                    "changed": int((raw != base).sum()),
                    "choices": int((raw.argmax(-1) != base.argmax(-1)).sum()),
                }
                self.receipt["checks"].append(info)
                self.save()
                print(
                    "repeat passed",
                    size,
                    first,
                    info["changed"],
                    info["choices"],
                    flush=True,
                )

    def run(self, out):
        self.check_repeats()
        if not self.args.quality_only:
            super().run(out)
        if self.args.mode == "piecewise":
            self.receipt["audit"] = self.audit
        elif self.args.profile:
            self.receipt["profile"] = self.profile_meta
        self.save()


class Full(Control, Session):
    pass


class Segments(Control, piecewise.SegmentSession):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["full", "piecewise"])
    p.add_argument("tag")
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--rows", nargs="+", type=int, default=[3, 5, 15, 16])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--prefix-rows", type=int, default=16)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--quality-only", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--require", nargs="+", default=[])
    p.add_argument("--comparator", choices=["release", "ablation"], default="release")
    p.add_argument("--exclude", nargs="+", default=["shared_mlp"])
    a = p.parse_args()
    assert (
        sorted(set(a.batches)) == a.batches
        and 1 <= min(a.batches) <= max(a.batches) <= 8
    )
    assert sorted(set(a.rows)) == a.rows and min(a.rows) > 1
    assert 1 <= a.rounds <= 24 and (not a.profile or a.rounds == 1)
    assert 1 <= a.warm < a.steps and a.prefix_rows >= 2 * max(a.batches)
    if a.extended:
        sizes = sorted(set(a.rows) | {1, 2, 4, 8, 16})
        os.environ["COMPILATION_CONFIG"] = json.dumps(
            {"cudagraph_capture_sizes": sizes, "max_cudagraph_capture_size": max(sizes)}
        )
    torch.set_num_threads(2)
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    test = (Full if a.mode == "full" else Segments)(a)
    path = ROOT / "runs" / (a.tag + ".jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode(), test.install(), path.open("x") as out:
        test.prepare()
        test.run(out)


if __name__ == "__main__":
    main()
