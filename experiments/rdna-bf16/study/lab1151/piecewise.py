"""Sum per-segment HIP event durations for one real vLLM prefill.

The policy banks share a worker, capture pool, compilation, weights and
token IDs. Time each replay individually for both breakable and compiled
PIECEWISE graphs. Eager breaks stay on the same fallback across arms.
"""

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import random
from itertools import permutations
from unittest.mock import patch

import torch
from vllm.compilation.cuda_graph import CUDAGraphWrapper

from graph_dual import (
    ARMS,
    ROOT,
    RDNAWorker,
    Sampler,
    SamplingParams,
    Session,
    build,
    cg,
)

PW = cg.CUDAGraphMode.PIECEWISE


def segments(entry, breakable):
    if not breakable:
        assert entry.cudagraph is not None
        return [entry.cudagraph], 0
    capture = entry.capture
    assert capture is not None
    graphs = []
    for segment in capture.segments:
        owner = getattr(segment, "__self__", None)
        if isinstance(owner, torch.cuda.CUDAGraph):
            assert segment == owner.replay
            graphs.append(owner)
    assert len(graphs) == capture.num_graphs > 0
    assert len(capture.segments) == capture.num_graphs + capture.num_eager_breaks
    return graphs, capture.num_eager_breaks


class SegmentSession(Session):
    def enable(self, arm):
        super().enable(arm)
        for callback, _, _ in self.dispatch.values():
            callback.eager = {}

    def select(self, arm):
        for wrapper, entries in zip(self.wrappers, self.bank[arm], strict=True):
            setattr(wrapper, self.entries_attr, entries)
        self.enable(arm)

    @contextlib.contextmanager
    def install(self):
        init = RDNAWorker.init_worker_extension
        original_capture = cg.CudaGraphManager.capture
        original_replay = torch.cuda.CUDAGraph.replay
        self.record = None
        self.ids = {}
        self.timer = None
        self.current = None

        def register(worker):
            result = init(worker)
            self.dispatch = {
                k: (op, op.graph, op.eager) for k, op in worker._rdna_dispatch.items()
            }
            assert "vllm" in self.dispatch
            return result

        def snapshot():
            return [getattr(w, self.entries_attr) for w in self.wrappers]

        def capture(manager, *args, **kw):
            result = original_capture(manager, *args, **kw)
            if (
                not isinstance(manager, cg.ModelCudaGraphManager)
                or manager._max_full_descs_to_capture is not None
            ):
                return result
            assert self.manager is None
            self.manager = manager
            self.breakable = bool(manager.use_breakable_cg)
            if self.breakable:
                runner = manager.breakable_cg_runner
                assert runner is not None and runner.entries
                self.wrappers = [runner]
                self.entries_attr = "entries"
            else:
                self.wrappers = [
                    w
                    for w in CUDAGraphWrapper._all_instances
                    if w.runtime_mode == PW and w.concrete_cudagraph_entries
                ]
                self.entries_attr = "concrete_cudagraph_entries"
            assert self.wrappers, "No PIECEWISE entries"
            self.layouts = {}
            self.bank["common"] = snapshot()
            descs = manager._capture_descs
            widths = sorted({d.num_tokens for d in descs[PW]})
            assert widths[-1] >= max(self.args.rows), (widths, self.args.rows)
            self.capture_rows = {
                n: next(w for w in widths if w >= n) for n in self.args.rows
            }
            targets = set(self.capture_rows.values())
            selected = [d for d in descs[PW] if d.num_tokens in targets]
            assert len(selected) == len(targets)
            try:
                manager._capture_descs = {PW: selected}
                for arm in self.arms[::-1] if self.args.reverse else self.arms:
                    self.enable(arm)
                    for wrapper in self.wrappers:
                        setattr(wrapper, self.entries_attr, {})
                    original_capture(manager, *args, **kw)
                    captured = snapshot()
                    graphs = {m: [] for m in targets}
                    breaks = {m: 0 for m in targets}
                    for entries in captured:
                        observed = []
                        for key, entry in entries.items():
                            desc = entry.batch_descriptor if self.breakable else key
                            width = desc.num_tokens
                            observed.append(width)
                            parts, eager = segments(entry, self.breakable)
                            graphs[width].extend(parts)
                            breaks[width] += eager
                        assert sorted(observed) == sorted(targets), (observed, targets)
                    for width, parts in graphs.items():
                        layout = len(parts), breaks[width]
                        assert self.layouts.setdefault(width, layout) == layout
                        for idx, graph in enumerate(parts):
                            assert id(graph) not in self.ids
                            self.ids[id(graph)] = (arm, width, idx)
                    self.bank[arm] = captured
                    assert all(not d.cold_misses for d, _, _ in self.dispatch.values())
                    print("PIECEWISE", arm, self.breakable, self.layouts, flush=True)
            finally:
                manager._capture_descs = descs
                self.select("common")
            return result

        def replay(g):
            if self.timer is None or id(g) not in self.ids:
                return original_replay(g)
            a, b = self.timer[len(self.rows)]
            a.record()
            original_replay(g)
            b.record()
            self.rows.append(self.ids[id(g)])

        with (
            patch.object(RDNAWorker, "init_worker_extension", register),
            patch.object(cg.CudaGraphManager, "capture", capture),
            patch.object(torch.cuda.CUDAGraph, "replay", replay),
        ):
            try:
                yield
            finally:
                if "common" in self.bank:
                    self.select("common")
                    for op, graph, eager in self.dispatch.values():
                        op.graph, op.eager = graph, eager

    def prepare(self):
        self.llm = build(True)
        assert set(self.bank) == {"common", *ARMS}
        self.events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(max(n for n, _ in self.layouts.values()))
        ]
        for a, b in self.events:
            a.record()
            b.record()
        torch.cuda.synchronize()
        self.prof = (
            ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if self.args.profile else None
        )
        self.select("worker")
        (state,) = self.llm.collective_rpc("rdna_dispatch_state")
        assert all(not info["missed"] for info in state.values())
        self.audit = {
            "state": state,
            "widths": self.capture_rows,
            "segments": len(self.events),
            "breakable": self.breakable,
            "layouts": self.layouts,
            "arms": ARMS,
            "incremental": self.incremental,
        }
        self.orders = {}

    def request(self, n, arm, diagnostic):
        self.select(arm)
        assert self.llm.reset_prefix_cache()
        self.rows = []
        seq = [32 + (101 + 7 * t) % 18000 for t in range(n)]
        result = []
        fn = Sampler.__call__

        def logits(obj, raw, batch):
            assert raw.shape == (1, 248320)
            if diagnostic:
                assert batch.positions[batch.logits_indices].item() == n - 1
                result.append(raw.detach().to("cpu", copy=True))
            return fn(obj, raw, batch)

        with patch.object(Sampler, "__call__", logits):
            self.timer = self.events
            if not diagnostic:
                self.begin_range(f"pw_{arm}_{n}")
            output = self.llm.generate(
                [{"prompt_token_ids": seq}],
                SamplingParams(
                    max_tokens=1, temperature=0, ignore_eos=True, detokenize=False
                ),
                use_tqdm=False,
            )
            torch.cuda.synchronize()
            if not diagnostic:
                self.end_range()
            self.timer = None
        width = self.capture_rows[n]
        count, breaks = self.layouts[width]
        assert len(self.rows) == count, (len(self.rows), count, n)
        assert {(a, m) for a, m, _ in self.rows} == {(arm, width)}
        order = [i for _, _, i in self.rows]
        assert sorted(order) == list(range(count))
        assert self.orders.setdefault(n, order) == order
        ms = [a.elapsed_time(b) for a, b in self.events[:count]]
        assert min(ms) > 0
        row = {
            "arm": arm,
            "prompt": n,
            "width": width,
            "incremental": self.incremental,
            "clock": "hip_event_per_segment",
            "eager_breaks": breaks,
            "history": hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
            "graph_ms": ms,
            "token": output[0].outputs[0].token_ids[0],
        }
        if diagnostic:
            assert len(result) == 1 and torch.isfinite(result[0]).all()
            return row, result[0]
        return row

    def run(self, out):
        rng = random.Random(self.args.seed)
        for n in self.args.rows[::-1] if self.args.reverse else self.args.rows:
            ref = None
            for arm in ARMS:
                row, raw = self.request(n, arm, True)
                if ref is None:
                    ref = raw
                changed = int((raw != ref).sum())
                assert arm not in ("stock", "repeat") or not changed, (arm, n, changed)
                row.pop("graph_ms")
                row.update(
                    changed=changed,
                    max_delta=float((raw.float() - ref.float()).abs().max()),
                    rel_l2=float(
                        (raw.float() - ref.float()).norm()
                        / ref.float().norm().clamp_min(1e-20)
                    ),
                )
                print(json.dumps({"check": row}, allow_nan=False), file=out, flush=True)
            order = list(permutations(ARMS))
            rng.shuffle(order)
            for r, perm in enumerate(order[: self.args.rounds]):
                for pos, arm in enumerate(perm):
                    row = self.request(n, arm, False)
                    row.update(
                        round=r,
                        slot=pos,
                        seed=self.args.seed,
                        reverse=self.args.reverse,
                    )
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    print(
                        "segments",
                        n,
                        arm,
                        r,
                        len(row["graph_ms"]),
                        round(sum(row["graph_ms"]), 4),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[3, 5, 15, 16])
    p.add_argument("--rounds", type=int, default=24)
    for name in ("incremental", "reverse", "profile", "extended"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    assert sorted(set(a.rows)) == a.rows and min(a.rows) > 1
    assert 1 <= a.rounds <= 24 and (not a.profile or a.rounds == 1)
    if a.extended:
        sizes = sorted(set(a.rows) | {1, 2, 4, 8, 16})
        os.environ["COMPILATION_CONFIG"] = json.dumps(
            {"cudagraph_capture_sizes": sizes, "max_cudagraph_capture_size": max(sizes)}
        )
    torch.set_num_threads(1)
    session = SegmentSession(a)
    lab = ROOT / "runs"
    with (
        torch.inference_mode(),
        session.install(),
        (lab / (a.tag + ".jsonl")).open("x") as handle,
    ):
        session.prepare()
        session.run(handle)
        (lab / (a.tag + ".audit.json")).write_text(
            json.dumps(session.audit, indent=2) + "\n"
        )
