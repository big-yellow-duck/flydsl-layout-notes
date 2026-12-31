"""Replay the BF16 projections from one real Qwen4 step in their observed order.

The live model provides every weight and every activation in memory. No tensors
or prompts are written to the log. The optional catalog keeps projection inputs
in a separate local directory for fixed-operand replays. Captures exclude the rest of the model.
The second replay adds an explicitly captured last LM head and FP32 cast if
observed. It is an isolated projection test, independent of serving capture scope.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gc, itertools, json, os, random, statistics
from graph_events import CLOCK, sample

import torch
import vllm
from vllm import LLM, SamplingParams
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from integration import Dispatcher, _override, _plans, gdn
from rotation_check import sequence, summary
from common import RUNS


@dataclass
class Call:
    x: torch.Tensor
    w: torch.Tensor
    ptr: int
    stream: int

    @property
    def shape(self):
        return (len(self.x), len(self.w), self.x.shape[1], self.w.stride(0))


class Recorder:
    def __init__(self):
        self.rows = set()
        self.calls = defaultdict(list)
        self.impl = rocm_unquantized_gemm_impl

    def __call__(self, x, w, bias=None):
        if (
            self.rows
            and x.ndim == 2
            and len(x) in self.rows
            and x.dtype == w.dtype == torch.bfloat16
        ):
            assert bias is None and x.stride() == (x.size(1), 1)
            assert x.data_ptr() % 16 == 0
            self.calls[len(x)].append(
                Call(
                    x.detach().clone(),
                    w.detach(),
                    x.data_ptr(),
                    torch.cuda.current_stream().cuda_stream,
                )
            )
        return self.impl(x, w, bias)


def capture(llm, tap, b, prefill, seed):
    tap.calls.clear()
    tap.impl = rocm_unquantized_gemm_impl
    llm.reset_prefix_cache()
    prompts = [
        dict(
            prompt_token_ids=[
                (seed + 197 * i + r * 7) % 18000 + 32 for r in range(prefill // b)
            ]
        )
        for i in range(b)
    ]
    tap.rows = {b, prefill}
    try:
        llm.generate(
            prompts,
            SamplingParams(
                temperature=0, ignore_eos=True, max_tokens=2, detokenize=False
            ),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
    finally:
        tap.rows = set()
    assert b in tap.calls
    return tap.calls


def describe(calls, m):
    head = [v for v in calls if len(v.w) == 248320]
    dense = [v for v in calls if len(v.w) != 248320]
    count = Counter(v.shape[1:] for v in dense)
    inputs = [(i, r) for i, r in enumerate(dense) if len(r.w) == 12288]
    bas = [(i, r) for i, r in enumerate(dense) if len(r.w) == 64]
    assert (
        len(inputs) == len(bas) == 30 and len({r.w.data_ptr() for _, r in inputs}) == 30
    )
    pairs = list(zip(inputs, bas, strict=True))
    eq = torch.stack([(q.x == ba.x).all() for (_, q), (_, ba) in pairs])
    facts = dict(
        m=m,
        projections=len(dense),
        lm_heads=len(head),
        streams=len({r.stream for r in dense}),
        adjacent=sum(j == i + 1 for (i, _), (j, _) in pairs),
        same_ptr=sum(q.ptr == ba.ptr for (_, q), (_, ba) in pairs),
        same_values=int(eq.sum()),
        same_stream=sum(q.stream == ba.stream for (_, q), (_, ba) in pairs),
        shapes={"/".join(map(str, d)): x for d, x in sorted(count.items())},
    )
    qs = [(i, r) for i, r in enumerate(dense) if len(r.w) == 9216]
    idxs = [(i, r) for i, r in enumerate(dense) if len(r.w) == 640]
    qsa = list(zip(qs, idxs, strict=True))
    assert len(qsa) == 10
    facts["qsa"] = dict(
        adjacent=sum(j == i + 1 for (i, _), (j, _) in qsa),
        same_ptr=sum(q.ptr == b.ptr for (_, q), (_, b) in qsa),
        same_values=int(
            torch.stack([(q.x == b.x).all() for (_, q), (_, b) in qsa]).sum()
        ),
        same_stream=sum(q.stream == b.stream for (_, q), (_, b) in qsa),
    )
    pairs.extend(qsa)
    # Recorder cloned each call separately. Restore genuine input aliasing.
    for (_, q), (_, ba) in pairs:
        if q.ptr == ba.ptr and q.stream == ba.stream and torch.equal(q.x, ba.x):
            ba.x = q.x
    return facts, dense, head[-1] if head else None


def save_operands(m, dense):
    """Keep the 80 actual pair and output inputs locally, without copying entire weights."""
    from safetensors.torch import save_file
    from real_roles import roles

    where = {
        dims[:3]: sid for sid, dims in roles.items() if sid in {109, 115, 110, 116, 24}
    }
    selected = [(where[v.shape[1:]], v) for v in dense if v.shape[1:] in where]
    assert len(selected) == 120, len(selected)
    before = []
    after = []
    verify = []
    for i in range(40):
        (main, x), (small, b), (out, z) = selected[3 * i : 3 * i + 3]
        assert (main, small) == ((110, 116) if i % 4 == 3 else (109, 115)), (
            i,
            main,
            small,
        )
        assert out == 24 and b.x is x.x
        before.append(x.x.cpu())
        after.append(z.x.cpu())
        for v in (x, b, z):
            idx = torch.arange(0, 96, device=v.w.device)
            verify.append(
                v.w[(idx * 107 + 5) % len(v.w), (idx * 307 + 71) % v.w.size(1)].cpu()
            )
    folder = RUNS / "stack_inputs"
    folder.mkdir(exist_ok=True)
    save_file(
        dict(
            before=torch.stack(before),
            after=torch.stack(after),
            samples=torch.stack(verify),
        ),
        str(folder / (str(m) + ".safetensors")),
    )


def stack(tap, dense, head, mode, rounds, seed, plans):
    ctrl = rocm_unquantized_gemm_impl
    graph, eager, pair_plans = plans
    dispatch = Dispatcher(
        dense[0].x.device,
        ctrl,
        graph,
        eager,
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: True,
    )
    entry = torch.ops.vllm.rocm_unquantized_gemm

    dual = {}
    assert mode == "graph"
    if pair_plans:
        for i, (q, b) in enumerate(zip(dense, dense[1:])):
            if q.x is not b.x or q.stream != b.stream:
                continue
            route = (
                len(q.x),
                len(q.w),
                len(b.w),
                q.x.size(1),
                q.w.stride(0),
                b.w.stride(0),
            )
            if (plan := pair_plans.get(route)) is not None:
                dual[i] = plan
    shared = {idx for i in dual for idx in (i, i + 1)}

    def body(save=False, use_pairs=False):
        ys = [] if save else None
        for i, v in enumerate(dense):
            if use_pairs and dual:
                if i - 1 in dual:
                    continue
                if i in dual:
                    out = dual[i](v.x, v.w, dense[i + 1].w)
                    if save:
                        ys.extend(out)
                    continue
            y = entry(v.x, v.w, None)
            if save:
                ys.append(y)
        return ys

    def logits():
        return entry(head.x, head.w, None).float()

    evict = torch.randn(24 << 20, device="cuda")
    graphs = []
    active = graph
    combined = []
    reached = [
        v.shape for i, v in enumerate(dense) if v.shape in active and i not in shared
    ]
    # A separate graph for each control avoids assuming address-independent
    # behavior. When a pair matches, include the unpaired worker in this race.
    methods = (ctrl, ctrl, dispatch, dispatch) if dual else (ctrl, ctrl, dispatch)
    for i, fn in enumerate(methods):
        tap.impl = fn
        dispatch.captured.clear()
        body(use_pairs=i == 2)
        if head is not None:
            logits()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            outputs = body(True, use_pairs=i == 2)
        g.replay()
        graphs.append((g, outputs))
        if fn is dispatch:
            expected = (
                set(reached)
                if i == 2
                else {v.shape for v in dense if v.shape in active}
            )
            assert expected == dispatch.captured, (
                expected - dispatch.captured,
                dispatch.captured - expected,
            )
        if head is not None:
            dispatch.captured.clear()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                body(use_pairs=i == 2)
                head_output = logits()
            g.replay()
            combined.append((g, head_output))
            if fn is dispatch:
                assert dispatch.captured == expected | ({head.shape} & active.keys())
    assert not dispatch.cold_misses
    errors = []
    for i, v in enumerate(dense):
        if v.shape not in active and i not in shared:
            continue
        a, b = graphs[0][1][i], graphs[2][1][i]
        # Only 260 logical channels of the 272 physical HC channels are consumed.
        width = 260 if len(v.w) == 272 else len(v.w)
        a = a[:, :width].float()
        b = b[:, :width].float()
        errors.append((a - b).norm() / a.norm().clamp_min(1e-20))
        if dual and i in shared:
            independent = graphs[3][1][i][:, :width].float()
            errors.append((a - independent).norm() / a.norm().clamp_min(1e-20))
    err = float(torch.stack(errors).max()) if errors else 0.0
    assert err < 0.006, err
    head_l2 = None
    head_changed = None
    if head is not None:
        a, b = combined[0][1], combined[2][1]
        assert a.dtype == b.dtype == torch.float32
        head_l2 = float((a - b).norm() / a.norm().clamp_min(1e-20))
        head_changed = int((a.argmax(1) != b.argmax(1)).sum())
        assert head_l2 < 0.006
    if dual:
        assert rounds % 24 == 0
        order = list(itertools.permutations(range(4))) * (rounds // 24)
        random.Random(seed).shuffle(order)
    else:
        order = sequence(seed, rounds)

    def measure(include_head):
        times = [[] for _ in methods]
        for r, perm in enumerate([order[-1], *order]):
            for idx in perm:
                evict.sum()
                graph = (combined if include_head else graphs)[idx][0]
                latency = sample(graph, 1)
                if r:
                    times[idx].append(latency)
        result = dict(times=times, **summary(times[:3], order))
        if dual:
            med = statistics.median
            delta = [100 * (1 - a / b) for a, b in zip(times[2], times[3], strict=True)]
            result.update(
                independent_us=med(times[3]),
                extra_saved_pct=100 * (1 - med(times[2]) / med(times[3])),
                extra_paired_pct=med(delta),
                extra_min_order_pct=min(
                    med(
                        x
                        for x, p in zip(delta, order, strict=True)
                        if (p.index(2) < p.index(3)) == flag
                    )
                    for flag in (False, True)
                ),
                extra_wins=sum(x > 0 for x in delta),
            )
        return result

    try:
        return dict(
            mode=mode,
            order=order,
            active=len(reached) + len(shared),
            paired_calls=len(dual),
            paired_gdn=sum(len(dense[i].w) == 12288 for i in dual),
            paired_qsa=sum(len(dense[i].w) == 9216 for i in dual),
            measured_rounds=rounds,
            head_active=head is not None and head.shape in active,
            clock=CLOCK,
            max_rel_l2=err,
            head_l2=head_l2,
            head_changed=head_changed,
            dense=measure(False),
            with_head=measure(True) if head else None,
        )
    finally:
        tap.impl = ctrl


def run(args):
    assert "norm_tree" in vllm.__file__, vllm.__file__
    tap = Recorder()
    lib = _override(tap)
    assert lib is not None
    llm = LLM(
        model=os.environ["MODEL_PATH"],
        trust_remote_code=True,
        language_model_only=True,
        dtype="bfloat16",
        quantization="modelopt",
        moe_backend="flydsl",
        max_num_seqs=8,
        max_model_len=24576,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        kv_cache_dtype="octave_k3v3_compact",
        kv_cache_memory_bytes=4 << 30,
        gpu_memory_utilization=0.95,
        seed=42,
        enforce_eager=True,
        disable_log_stats=False,
    )
    cfg = llm.llm_engine.vllm_config
    if not args.audit:
        graph, eager = _plans("gfx1151")
        plans = (
            graph,
            eager,
            {}
            if args.independent
            else {**gdn.plans("gfx1151", None), **gdn.plans("gfx1151", None, "qsa")},
        )
    work = [(1, 512), (2, 64), (4, 16), (8, 128)]
    if args.all or args.catalog:
        work.extend([(3, 96), (5, 160), (6, 192), (7, 224)])
    if args.catalog:
        assert args.audit, "Use --catalog with --audit"
        work.extend([(1, 32), (1, 256), (1, 24), (1, 40), (1, 48), (1, 56)])
    if args.supplement:
        assert args.catalog and args.audit
        work = [(1, 48), (1, 56)] if args.upper else [(1, 24), (1, 40)]
    observed = set()
    with (RUNS / (args.tag + ".jsonl")).open("w") as f:
        for b, prefill in reversed(work) if args.reverse else work:
            gc.collect()
            torch.cuda.empty_cache()
            calls = capture(llm, tap, b, prefill, args.seed)
            for m in (b, prefill):
                if m not in calls or m > 8 and b not in (1, 2, 4, 8):
                    continue
                if args.catalog and (m in observed or (args.supplement and m == 1)):
                    continue
                observed.add(m)
                row, dense, head = describe(calls[m], m)
                if args.catalog:
                    save_operands(m, dense)
                    weights = {}
                    streams = {}
                    row["columns"] = [
                        "n",
                        "k",
                        "weight_stride",
                        "weight_index",
                        "stream_index",
                    ]
                    row["order"] = [
                        [
                            *v.shape[1:],
                            weights.setdefault(v.w.data_ptr(), len(weights)),
                            streams.setdefault(v.stream, len(streams)),
                        ]
                        for v in dense
                    ]
                    assert len(row["order"]) == row["projections"]
                row.update(batch=b, seed=args.seed, rounds=args.rounds)
                print(
                    "observed",
                    {k: v for k, v in row.items() if k != "order"},
                    flush=True,
                )
                if not args.audit:
                    mode = "graph"
                    rounds = args.rounds
                    with (
                        set_current_vllm_config(cfg),
                        torch.cuda.stream(torch.cuda.Stream()),
                    ):
                        row.update(
                            stack(tap, dense, head, mode, rounds, args.seed + m, plans)
                        )
                    print(
                        "latency",
                        m,
                        mode,
                        row["active"],
                        row["dense"]["saved_pct"],
                        (row["with_head"] or {}).get("saved_pct"),
                        flush=True,
                    )
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                del dense, head
            tap.calls.clear()
    if args.catalog:
        assert observed == (
            ({48, 56} if args.upper else {24, 40})
            if args.supplement
            else {*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512}
        )
    llm.llm_engine.engine_core.shutdown()
    del lib, llm


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--catalog", action="store_true")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--supplement", action="store_true")
    p.add_argument("--upper", action="store_true")
    p.add_argument("--reverse", action="store_true")
    with torch.inference_mode():
        run(p.parse_args())
