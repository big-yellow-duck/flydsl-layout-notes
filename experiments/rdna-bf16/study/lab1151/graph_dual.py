"""Compare full decode graphs in one vLLM process with the same token history.

Only the private in-process diagnostic changes the captured graph. Prefill
always runs through the same worker. Each timed sample starts a new request,
so recurrent state is never reused across arms. No weights or logits are saved.
"""

import argparse
import contextlib
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
from unittest.mock import patch

import torch
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.worker.gpu import cudagraph_utils as cg
from vllm.v1.worker.gpu.sample.sampler import Sampler
from integration import Dispatcher, RDNAWorker
from model_factory import build
from request_ids import public_ids

ARMS = ("stock", "repeat", "independent", "worker")
ROOT = Path(__file__).resolve().parent
FULL = cg.CUDAGraphMode.FULL


class Session:
    """Use vLLM's capture logic with separate full-graph maps for each policy."""

    def __init__(self, args):
        self.args = args
        self.arms = ARMS
        self.incremental = getattr(args, "incremental", False)
        self.manager = None
        self.bank = {}
        self.dispatch = {}
        self.rows = []

    def enable(self, arm):
        # These are the original opaque operator callbacks. Keeping the
        # model graph and the custom-op boundaries identical avoids a change
        # in the AOT partitioning between compared variants.
        for name, (callback, graph, eager) in self.dispatch.items():
            if self.incremental:
                # Baseline and repeat keep all single and paired projections.
                # The third arm adds HC, then the fourth adds shared experts.
                if name == "shared_mlp":
                    active = arm == "worker"
                elif name == "hc_up_mix":
                    active = arm in ("worker", "independent")
                else:
                    active = True
            else:
                active = arm == "worker" or (arm == "independent" and name == "vllm")
            callback.graph = graph if active else {}
            callback.eager = eager if active else {}

    def select(self, arm):
        self.manager.graphs, self.manager.graph_outputs = self.bank[arm]
        self.enable(arm)

    @contextlib.contextmanager
    def install(self):
        init = RDNAWorker.init_worker_extension
        capture = cg.CudaGraphManager.capture
        replay = cg.CudaGraphManager.run_fullgraph

        def install_worker(worker):
            value = init(worker)
            self.dispatch = {
                k: (d, d.graph, d.eager) for k, d in worker._rdna_dispatch.items()
            }
            assert "vllm" in self.dispatch
            return value

        def build_bank(manager, *args, **kwargs):
            if (
                not isinstance(manager, cg.ModelCudaGraphManager)
                or manager._max_full_descs_to_capture is not None
            ):
                return capture(manager, *args, **kwargs)
            assert self.manager is None and self.dispatch
            capture(manager, *args, **kwargs)
            self.manager = manager
            original = manager.graphs, manager.graph_outputs
            descs = manager._capture_descs
            # Allocate all four measured arms identically. The ordinary
            # graphs above remain available for common prefills and warmups.
            sizes = sorted({d.num_tokens for d in descs[FULL]})
            self.capture_rows = {
                b: next(m for m in sizes if m >= b) for b in self.args.batches
            }
            needed = [
                d for d in descs[FULL] if d.num_tokens in self.capture_rows.values()
            ]
            assert set(self.capture_rows.values()) == {d.num_tokens for d in needed}
            assert all(d.num_ubatches == 1 and not d.num_active_loras for d in needed)
            self.bank["common"] = original
            try:
                manager._capture_descs = {FULL: needed}
                for arm in self.arms[::-1] if self.args.reverse else self.arms:
                    self.enable(arm)
                    manager.graphs = {}
                    manager.graph_outputs = {}
                    capture(manager, *args, **kwargs)
                    assert set(manager.graphs) == set(needed)
                    assert all(not d.cold_misses for d, _, _ in self.dispatch.values())
                    self.bank[arm] = (manager.graphs, manager.graph_outputs)
                    print(
                        "FULL",
                        arm,
                        sorted(d.num_tokens for d in manager.graphs),
                        flush=True,
                    )
            finally:
                manager._capture_descs = descs
                manager.graphs, manager.graph_outputs = original
                self.enable("worker")

        def play(manager, desc):
            if manager is not self.manager or self.timer is None:
                return replay(manager, desc)
            i = len(self.rows)
            a, b = self.timer[i]
            a.record()
            replay(manager, desc)
            b.record()
            self.rows.append(desc.num_tokens)

        self.timer = None
        original = Dispatcher.__call__

        def observe(dispatch, x, weight, bias=None):
            if (
                self.current is not None
                and weight.ndim == 2
                and weight.size(0) == 248320
            ):
                shape = x.size(0), *weight.shape, weight.stride(0)
                assert not dispatch.capturing() and bias is None
                self.headers.setdefault(self.current, []).append(
                    dict(shape=shape, selected=shape in dispatch.eager)
                )
            return original(dispatch, x, weight, bias)

        self.current = None
        self.headers = {}
        watch = (
            patch.object(Dispatcher, "__call__", observe)
            if getattr(self.args, "profile", False)
            else contextlib.nullcontext()
        )
        with (
            watch,
            patch.object(RDNAWorker, "init_worker_extension", install_worker),
            patch.object(cg.CudaGraphManager, "capture", build_bank),
            patch.object(cg.CudaGraphManager, "run_fullgraph", play),
        ):
            yield
        if self.manager is not None:
            self.manager.graphs, self.manager.graph_outputs = self.bank["common"]
            self.enable("worker")

    def prepare(self):
        self.llm = build(True)
        assert self.manager is not None and set(self.bank) == set(self.arms) | {
            "common"
        }
        if self.incremental:
            (state,) = self.llm.collective_rpc("rdna_dispatch_state")
            for name in ("hc_up_mix", "shared_mlp"):
                assert state[name]["captured"] and not state[name]["missed"]
        if getattr(self.args, "profile", False):
            (state,) = self.llm.collective_rpc("rdna_dispatch_state")
            assert all(not v["missed"] for v in state.values())
            folder = ROOT / "runs" / self.args.tag
            folder.mkdir(exist_ok=True)
            heads = [
                list(key)
                for key in self.dispatch["vllm"][2]
                if key[1:3] == (248320, 2048)
            ]
            self.profile_meta = dict(
                state=state,
                capture_rows=self.capture_rows,
                heads=heads,
                observed=self.headers,
                incremental=self.incremental,
            )
        self.events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(self.args.steps)
        ]
        for pair in self.events:
            for event in pair:
                event.record()
        torch.cuda.synchronize()
        self.prof = (
            ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if self.args.profile else None
        )
        print(
            "ARM TABLES",
            {name: (len(g), len(e)) for name, (_, g, e) in self.dispatch.items()},
            flush=True,
        )

    def begin_range(self, tag):
        torch.cuda.synchronize()
        if self.prof:
            self.current = tag
            self.prof.roctxProfilerResume(0)
            self.prof.roctxRangePushA(tag.encode())

    def end_range(self):
        torch.cuda.synchronize()
        if self.prof:
            self.prof.roctxRangePop()
            self.prof.roctxProfilerPause(0)
            self.current = None

    def request(self, arm, b, forced=None, diagnostic=False):
        # Keep the common prefill small enough to enforce a bitwise
        # duplicate-control check. Longer prompts have a separate diagnostic.
        n = getattr(
            self.args,
            "prompt",
            self.args.prefix_rows // b
            if hasattr(self.args, "prefix_rows")
            else 16 // b,
        )
        assert n >= 2
        steps = self.args.steps
        prompts = [
            [32 + (101 + i * 197 + t * 7) % 18000 for t in range(n)] for i in range(b)
        ]
        self.select("worker")
        self.manager.graphs, self.manager.graph_outputs = self.bank["common"]
        assert self.llm.reset_prefix_cache()
        engine = self.llm.llm_engine
        ids = list(
            self.llm.enqueue(
                [dict(prompt_token_ids=p) for p in prompts],
                SamplingParams(
                    temperature=0,
                    ignore_eos=True,
                    max_tokens=steps,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                    detokenize=False,
                ),
                use_tqdm=False,
            )
        )
        public = public_ids(engine, ids)
        assert len(set(public)) == b
        answers = {}
        sampler = Sampler.__call__
        recorded = []
        order = None
        logical = None
        tick = 0
        if forced is not None:
            target = torch.tensor(
                forced, device="cuda", dtype=torch.int64
            ).T.contiguous()

        def sample(obj, raw, batch):
            nonlocal tick, order, logical, target
            assert batch.num_reqs == b == len(raw)
            t = tick
            tick += 1
            if order is None:
                order = tuple(batch.req_ids)
                logical = []
                for key in order:
                    (index,) = [
                        i
                        for i, r in enumerate(ids)
                        if key == r or key.startswith(r + "-")
                    ]
                    logical.append(index)
                assert sorted(logical) == list(range(b))
                if forced is not None:
                    target = target[:, logical].contiguous()
            assert order == tuple(batch.req_ids)
            if diagnostic:
                pos = batch.positions[batch.logits_indices].tolist()
                observed = batch.input_ids[batch.logits_indices].tolist()
                assert pos == [n - 1 + t] * b
                if forced is not None:
                    expected = [
                        forced[i][t - 1] if t else prompts[i][-1] for i in logical
                    ]
                    assert observed == expected
                recorded.append(raw.detach().to(device="cpu", copy=True))
            result = sampler(obj, raw, batch)
            if forced is not None:
                result.sampled_token_ids.view(-1).copy_(target[t])
            return result

        self.rows = []
        self.timer = None
        warm = self.args.warm
        measuring = False
        calls = 0

        def advance():
            nonlocal calls
            assert engine.has_unfinished_requests() and calls < steps + 5, (
                calls,
                tick,
                steps,
            )
            calls += 1
            for resp in engine.step():
                if resp.finished:
                    assert resp.request_id not in answers
                    answers[resp.request_id] = list(resp.outputs[0].token_ids)

        with patch.object(Sampler, "__call__", sample):
            while tick < steps:
                if tick == 1:
                    self.select(arm)
                if tick == warm and not measuring:
                    self.timer = self.events
                    if not diagnostic:
                        self.begin_range(f"dual_{arm}_{b}")
                    measuring = True
                advance()
            torch.cuda.synchronize()
            if not diagnostic:
                self.end_range()
            self.timer = None
            # Async scheduling may publish the final output in an engine
            # step without another model forward. Keep it outside the window.
            timed_end = calls
            while engine.has_unfinished_requests():
                advance()
        self.enable("worker")
        assert tick == steps and len(answers) == b, (
            tick,
            calls,
            steps,
            len(answers),
            b,
        )
        assert self.rows == [self.capture_rows[b]] * (steps - warm), (self.rows, b)
        produced = [answers[key] for key in public]
        assert forced is None or produced == forced
        latencies = [a.elapsed_time(e) for a, e in self.events[: len(self.rows)]]
        assert min(latencies) > 0
        digest = hashlib.sha256(json.dumps(produced).encode()).hexdigest()
        raw = None
        if diagnostic:
            raw = torch.stack(recorded)[:, [logical.index(i) for i in range(b)]]
            assert torch.isfinite(raw).all()
        return (
            dict(
                arm=arm,
                batch=b,
                capture_rows=self.capture_rows[b],
                prompt=n,
                history=digest,
                steps=steps,
                warm=warm,
                graph_ms=latencies,
                clock="hip_event_per_replay",
                drain_steps=calls - timed_end,
            ),
            produced,
            raw,
        )

    def run(self, file):
        rng = random.Random(self.args.seed)
        for b in self.args.batches[::-1] if self.args.reverse else self.args.batches:
            _, tokens, ref = self.request("stock", b, diagnostic=True)
            for arm in ARMS:
                row, _, observed = self.request(arm, b, tokens, diagnostic=True)
                if not torch.equal(observed[0], ref[0]):
                    raise AssertionError(
                        (
                            "Mismatched prefill",
                            arm,
                            b,
                            row["prompt"],
                            int((observed[0] != ref[0]).sum()),
                            float((observed[0] - ref[0]).abs().max()),
                        )
                    )
                changed = int((observed.argmax(-1) != ref.argmax(-1)).sum())
                count = int((observed != ref).sum())
                if arm in ("stock", "repeat"):
                    assert count == 0, (arm, b, count)
                # Limit the transient float copies on shared host memory.
                errors = [
                    float(
                        (v.float() - w.float()).norm()
                        / w.float().norm().clamp_min(1e-9)
                    )
                    for v, w in zip(observed, ref)
                ]
                diag = dict(
                    incremental=self.incremental,
                    arm=arm,
                    batch=b,
                    capture_rows=self.capture_rows[b],
                    prompt=row["prompt"],
                    history=row["history"],
                    logits=ref.numel(),
                    changed=count,
                    choices=changed,
                    steps=self.args.steps,
                    max_rel_l2=max(errors),
                )
                print("PARITY", diag, flush=True)
                print(json.dumps({"check": diag}), file=file, flush=True)
                del observed
            del ref
            orders = list(itertools.permutations(ARMS))
            rng.shuffle(orders)
            for repeat, order in enumerate(orders[: self.args.rounds]):
                for slot, arm in enumerate(order):
                    row, _, _ = self.request(arm, b, tokens)
                    row.update(
                        incremental=self.incremental,
                        slot=slot,
                        round=repeat,
                        seed=self.args.seed,
                        reverse=self.args.reverse,
                    )
                    print(json.dumps(row, allow_nan=False), file=file, flush=True)
                    print(
                        b,
                        repeat,
                        arm,
                        round(statistics.mean(row["graph_ms"]), 3),
                        flush=True,
                    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument(
        "--batches", type=lambda s: list(map(int, s.split(","))), default="1,4,8"
    )
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument(
        "--prefix-rows",
        type=int,
        default=16,
        help="Target total prompt rows, rounded down per batch",
    )
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument(
        "--incremental",
        action="store_true",
        help="Compare pairs twice, pairs + HC, then pairs + HC + shared",
    )
    a = ap.parse_args()
    assert 1 <= a.rounds <= 24 and 1 < a.warm < a.steps
    assert sorted(set(a.batches)) == a.batches and set(a.batches) <= set(range(1, 9))
    assert not a.profile or a.rounds == 1
    torch.set_num_threads(1)
    session = Session(a)
    with (
        torch.inference_mode(),
        session.install(),
        (ROOT / "runs" / (a.tag + ".jsonl")).open("x") as out,
    ):
        session.prepare()
        session.run(out)
        if a.profile:
            (ROOT / "runs" / a.tag / "plans.json").write_text(
                json.dumps(session.profile_meta, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
