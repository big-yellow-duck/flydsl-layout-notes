"""Compare stock Octave FULL graphs with only the shared-expert implementation varied.

Use graph_dual's same-history request assertions. The model never sees generated
IDs from the trial graphs. No sampled timings are saved. The only new operation
is the shared expert. Both copies per arm execute all 40 shared layers and all
ten stock Octave QSA layers, checked at graph recording time.
"""

import argparse
from collections import Counter
import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import vllm
import integration
from integration import shared
from graph_dual import cg, FULL, Session, RDNAWorker

HERE = Path(__file__).resolve().parents[1]
SPEC = HERE / "plan.json"
CONFIG = json.loads(SPEC.read_bytes())
ARCH = "gfx1151"
KINDS = ("stock", "ordered", "throughput")


def make_plan(rows, kind, compiled):
    # Pass the private m=8 control through the low-level kernel builder. vLLM
    # uses a generic GEMM after m=5. Production deliberately excludes that
    # domain from the native-compatible ordered fast path.
    from shared_mlp import ordered

    table = {}
    for m in rows:
        key = (m, 1024, 2048, 2112)
        cfg = CONFIG[str(m)][kind]
        if kind == "ordered":
            pair = tuple(
                shared.OrderedPlan(
                    ordered.parameters(
                        m,
                        up,
                        ordered.Ordered(**cfg[name]),
                        512,
                        fused_activation=up and compiled,
                    )
                )
                for name, up in [("up", True), ("down", False)]
            )
        else:
            up, down = shared.plans({key: cfg})[key]
            if compiled:
                p, *tail = up
                assert p[-1] == 0 and len(p) == 9
                up = ((*p[:-1], 1), *tail)
            pair = (up, down)
        table[key] = pair
    return table


class Trial(Session):
    def __init__(self, args, emit):
        super().__init__(args)
        self.arms = (
            "stock",
            "ordered",
            "throughput",
            "worker",
            "ordered2",
            "throughput2",
        )
        self.emit = emit
        self.current = None
        self.timer = None
        self.headers = {}
        self.plans = {"stock": {}}

    @staticmethod
    def policy(name):
        if name == "worker":
            return "stock"
        return name.removesuffix("2")

    def enable(self, name):
        self.shared.graph = self.plans[self.policy(name)]

    def initialize(self, worker):
        from vllm.forward_context import is_forward_context_available

        arch = torch.cuda.get_device_properties(worker.device).gcnArchName.split(":")[0]
        assert arch == ARCH
        worker._rdna_libs = {}
        worker._rdna_dispatch = {}
        # A private table enables only the registered shared layer. Initial
        # graphs and all prefills use the untouched independent implementation.
        specs = {
            (m, 1024, 2048, 2112): CONFIG[str(m)]["throughput"]
            for m in self.args.batches
        }
        with patch.object(shared, "specs", return_value=specs):
            shared.install(worker, arch, is_forward_context_available)
        assert set(worker._rdna_dispatch) == {"shared_mlp"}
        assert set(integration._direct_ops) == {"shared_mlp"}
        self.shared = worker._rdna_dispatch["shared_mlp"]
        self.enable("stock")
        self.dispatch = {"shared_mlp": (self.shared, {}, {})}
        integration._compile_scope(worker, arch, vllm.__file__)

    @contextlib.contextmanager
    def install(self):
        capture = cg.CudaGraphManager.capture
        replay = cg.CudaGraphManager.run_fullgraph

        def init(worker):
            return self.initialize(worker)

        def bank(manager, *args, **kwargs):
            if (
                not isinstance(manager, cg.ModelCudaGraphManager)
                or manager._max_full_descs_to_capture is not None
            ):
                return capture(manager, *args, **kwargs)
            assert self.manager is None
            self.enable("stock")
            capture(manager, *args, **kwargs)
            self.manager = manager
            initial = manager.graphs, manager.graph_outputs
            self.bank["common"] = initial
            original = manager._capture_descs
            needed = [d for d in original[FULL] if d.num_tokens in self.args.batches]
            assert all(d.num_ubatches == 1 and not d.num_active_loras for d in needed)
            assert len(needed) == len(self.args.batches)
            self.capture_rows = {d.num_tokens: d.num_tokens for d in needed}
            assert self.shared.activation_mode in ("compiled", "hip", "native")
            for kind in KINDS[1:]:
                self.plans[kind] = make_plan(
                    self.capture_rows, kind, self.shared.activation_mode == "compiled"
                )
            self.emit(
                "capture_plan",
                rows=list(self.capture_rows),
                activation=self.shared.activation_mode,
                plans={
                    k: {str(shape): str(p) for shape, p in v.items()}
                    for k, v in self.plans.items()
                },
            )
            qsa = torch.ops._C
            self.sign_tensors = {}

            qsa_call = qsa.octave_decode_sparse
            shared_call = shared._run
            native_call = self.shared.fallback

            def check_qsa(*args, **kw):
                # Observe each recorded call without modifying its arguments.
                out, q, packed, _, _, _, tmp, keys, values, _, _, fmt, pos, wtab, wtags, stab, stags = args
                assert not kw and fmt == 19 and packed.dtype == torch.uint8
                assert tmp.dtype == torch.float32
                assert out.dtype == q.dtype == wtab.dtype == stab.dtype == torch.bfloat16
                assert pos is not None and wtags is not None and stags is not None
                assert keys.data_ptr() == values.data_ptr()
                if torch.cuda.is_current_stream_capturing():
                    attention[len(q)] += 1
                    self.sign_tensors[keys.data_ptr()] = keys
                return qsa_call(*args)

            def check_project(plan, x, w, g, d, *a, **kw):
                if torch.cuda.is_current_stream_capturing():
                    assert (
                        plan == self.plans[self.policy(arm)][len(x), 1024, 2048, 2112]
                    )
                    projected[len(x)] += 1
                return shared_call(plan, x, w, g, d, *a, **kw)

            def check_native(x, w, g, d, *a, **kw):
                if torch.cuda.is_current_stream_capturing():
                    independent[len(x)] += 1
                return native_call(x, w, g, d, *a, **kw)

            try:
                manager._capture_descs = {FULL: needed}
                with (
                    patch.object(qsa, "octave_decode_sparse", check_qsa),
                    patch.object(shared, "_run", check_project),
                    patch.object(self.shared, "fallback", check_native),
                ):
                    for arm in self.arms[::-1] if self.args.reverse else self.arms:
                        attention = Counter()
                        projected = Counter()
                        independent = Counter()
                        self.enable(arm)
                        self.shared.ready.clear()
                        self.shared.captured.clear()
                        manager.graphs = {}
                        manager.graph_outputs = {}
                        capture(manager, *args, **kwargs)
                        self.emit(
                            "record",
                            arm=arm,
                            rows=sorted(d.num_tokens for d in manager.graphs),
                            attention=dict(attention),
                            trials=dict(projected),
                            independent=dict(independent),
                            ready=sorted(self.shared.ready),
                            captured=sorted(self.shared.captured),
                            misses=sorted(self.shared.cold_misses),
                        )
                        assert set(manager.graphs) == set(needed)
                        assert not self.shared.cold_misses
                        assert set(self.shared.graph) == self.shared.captured
                        for m in self.capture_rows:
                            assert attention[m] == 10, (arm, attention)
                            assert projected[m] == (
                                0 if self.policy(arm) == "stock" else 40
                            ), (arm, projected)
                            assert independent[m] + projected[m] == 40, (
                                arm,
                                independent,
                            )
                        self.bank[arm] = (manager.graphs, manager.graph_outputs)
            finally:
                manager._capture_descs = original
                manager.graphs, manager.graph_outputs = initial
                self.enable("stock")

        def play(manager, desc):
            if manager is not self.manager or self.timer is None:
                return replay(manager, desc)
            a, b = self.timer[len(self.rows)]
            a.record()
            replay(manager, desc)
            b.record()
            self.rows.append(desc.num_tokens)

        with (
            patch.object(RDNAWorker, "init_worker_extension", init),
            patch.object(cg.CudaGraphManager, "capture", bank),
            patch.object(cg.CudaGraphManager, "run_fullgraph", play),
        ):
            yield
        if self.manager is not None:
            self.manager.graphs, self.manager.graph_outputs = self.bank["common"]
            self.enable("stock")


def compare(x, y, n):
    assert x.shape == y.shape and x.dtype == y.dtype
    equal = (x.view(torch.uint8) == y.view(torch.uint8)).view(*x.shape, -1).all(-1)
    delta = (x - y).abs()
    choice = x.argmax(-1) != y.argmax(-1)
    mask = choice & (x.softmax(-1).amax(-1) > 0.9)
    return dict(
        changed=(~equal).sum((1, 2)).tolist(),
        rows=(~equal).any(-1).sum(-1).tolist(),
        top=choice.sum(-1).tolist(),
        high=mask.sum(-1).tolist(),
        max_abs=float(delta.max()),
        first=next((n - 1 + i for i, z in enumerate(equal.all((1, 2))) if not z), None),
    )


def trial(a):
    assert os.getenv("KV_DTYPE") == "octave_k3v3_compact" and a.history
    torch.set_num_threads(4)

    def emit(stage, **row):
        print(
            json.dumps(dict(stage=stage, **row), allow_nan=False), file=out, flush=True
        )
        if stage != "compare":
            print(stage, str(row)[:420], flush=True)

    old = (
        {}
        if not a.history
        else json.loads((HERE / (a.history + "_tokens.json")).read_bytes())
    )
    with (
        (HERE / (a.tag + ".jsonl")).open("x") as out,
        (HERE / (a.tag + "_tokens.json")).open("x") as tokens_out,
    ):
        emit(
            "options",
            args=vars(a),
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
            plan=sha256(SPEC.read_bytes()).hexdigest(),
            torch=torch.__version__,
            vllm=vllm.__version__,
            model=Path(os.environ["MODEL_PATH"]).name,
        )
        s = Trial(a, emit)
        written = {}
        with torch.inference_mode(), s.install():
            s.prepare()
            from vllm.v1.attention.ops.rocm_octave import sign_bits
            def check_signs(location):
                expected = sign_bits(256)
                assert s.sign_tensors
                assert all(torch.equal(signs.cpu(), expected) for signs in s.sign_tensors.values())
                emit("signs", when=location, tables=len(s.sign_tensors), sha=sha256(expected.numpy().tobytes()).hexdigest())
            check_signs("before")
            cfg = s.llm.llm_engine.vllm_config
            emit(
                "ready",
                cache=str(cfg.cache_config.cache_dtype),
                model_dtype=str(cfg.model_config.dtype),
                mode=str(cfg.compilation_config.cudagraph_mode),
                qsa="torch.ops._C.octave_decode_sparse",
                qkv="packed uint8 format=19 with BF16 window and sink tables",
            )
            for b in a.batches[::-1] if a.reverse else a.batches:
                for n in sorted(set([*a.lengths, 16 // b]), reverse=a.reverse):
                    case = f"{b}/{n}"
                    a.prompt = n
                    base, tokens, ref = s.request(
                        "stock", b, old[case] if old else None, diagnostic=True
                    )
                    assert ref.shape == (a.steps, b, 248320)
                    written[case] = tokens
                    tokens_out.seek(0)
                    json.dump(written, tokens_out)
                    tokens_out.truncate()
                    tokens_out.flush()
                    saved = {"stock": ref}
                    arms = [
                        "ordered",
                        "throughput",
                        "worker",
                        "throughput2",
                        "ordered2",
                        "stock",
                        "ordered",
                        "throughput",
                    ]
                    if a.reverse:
                        arms = [
                            "throughput",
                            "ordered",
                            "worker",
                            "ordered2",
                            "throughput2",
                            "stock",
                            "throughput",
                            "ordered",
                        ]
                    emit(
                        "reference",
                        case=case,
                        history=base["history"],
                        sha=sha256(ref.view(torch.uint8).numpy().tobytes()).hexdigest(),
                        dtype=str(ref.dtype),
                        numel=ref.numel(),
                    )
                    for i, arm in enumerate(arms):
                        record, _, observed = s.request(arm, b, tokens, diagnostic=True)
                        assert record["history"] == base["history"]
                        policy = s.policy(arm)
                        paired = compare(ref, observed, n)
                        within = (
                            compare(saved[policy], observed, n)
                            if policy in saved and policy != "stock"
                            else (paired if policy == "stock" else None)
                        )
                        if policy not in saved:
                            saved[policy] = observed
                        emit(
                            "compare",
                            case=case,
                            arm=arm,
                            policy=policy,
                            history=record["history"],
                            sha=sha256(
                                observed.view(torch.uint8).numpy().tobytes()
                            ).hexdigest(),
                            n=i,
                            vs_stock=paired,
                            repeat=within,
                        )
                        print(
                            case,
                            i,
                            arm,
                            "vs stock",
                            sum(paired["rows"]),
                            sum(paired["top"]),
                            "vs 1st",
                            sum(within["rows"]) if within else "n/a",
                            flush=True,
                        )
                        del observed
                    del saved, ref
            check_signs("after")
        emit("complete", cases=len(written))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--steps", type=int, default=34)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--lengths", type=int, nargs="+", default=[31, 32, 33, 128])
    ap.add_argument("--history")
    ap.add_argument("--reverse", action="store_true")
    ap.set_defaults(profile=False, warm=1)
    trial(ap.parse_args())
