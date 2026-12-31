"""Isolate the final DPP order, and test native four-row chunks at M8.

All attention and shared activation checks come from check.Trial. Across all
captured shared-expert paths, only the two registered inner implementations
change. All trajectories consume fixed target tokens after an identical prefill.
"""

import argparse
import contextlib
import json
import os
from collections import Counter
from hashlib import sha256
from unittest.mock import patch

import shared_mlp
import torch
from integration import shared
from shared_mlp import ordered

from shared_determinism import check, dpp
from teacher import fingerprint, suites

HERE = check.HERE


class Controls(check.Trial):
    def __init__(self, a, emit, variant):
        super().__init__(a, emit)
        self.arms = ("stock", "worker", "ordered", "dpp", "throughput", "chunk4")
        self.variant = variant
        self.active = None
        self.chunked = Counter()
        self.calls = Counter()

    @staticmethod
    def policy(name):
        if name == "chunk4":
            return "stock"
        if name == "dpp":
            return "ordered"
        return check.Trial.policy(name)

    def enable(self, name):
        self.active = name
        super().enable(name)

    @contextlib.contextmanager
    def install(self):
        configure = shared.activation_enabled
        original = shared._run
        compiled = shared._compiled
        seen = False

        def activation(act):
            nonlocal seen
            enabled = configure(act)
            if enabled and not seen:
                seen = True
                native = self.shared.fallback

                def independent(x, w, g, d):
                    if self.active == "chunk4" and len(x) > 4:
                        assert len(x) == 8
                        if torch.cuda.is_current_stream_capturing():
                            self.chunked[len(x)] += 1
                        return torch.cat(
                            [native(part, w, g, d) for part in x.split(4, dim=0)], dim=0
                        )
                    return native(x, w, g, d)

                self.shared.fallback = independent
            return enabled

        def change_callee(fn):
            def call(*args, **kwargs):
                if self.active != "dpp":
                    return fn(*args, **kwargs)
                with patch.object(shared_mlp, "ordered", self.variant):
                    return fn(*args, **kwargs)

            return call

        def observe(fn, label):
            def invoke(up, tensors, params):
                if torch.cuda.is_current_stream_capturing():
                    assert self.active == label
                    self.calls[label, len(tensors[0]), "up" if up else "down"] += 1
                return fn(up, tensors, params)

            return invoke

        with (
            super().install(),
            patch.object(shared, "activation_enabled", activation),
            patch.object(shared, "_run", change_callee(original)),
            patch.object(shared, "_compiled", change_callee(compiled)),
            patch.object(ordered, "checked", observe(ordered.checked, "ordered")),
            patch.object(self.variant, "checked", observe(self.variant.checked, "dpp")),
        ):
            yield

    def validate(self):
        assert self.calls == Counter(
            {
                (arm, m, stage): 40
                for arm in ["ordered", "dpp"]
                for m in self.capture_rows
                for stage in ("up", "down")
            }
        )
        assert self.chunked == Counter({8: 40} if 8 in self.capture_rows else {})
        self.emit(
            "extensions",
            calls={"/".join(map(str, k)): v for k, v in self.calls.items()},
            split=dict(self.chunked),
            shape_table_computed=True,
        )

    def replay(self, arm, prompts, targets):
        # graph_dual builds its synthetic input as dict(prompt_token_ids=p).
        # Replace these fresh lists before submission. The diagnostic also
        # validates their last input and every successive forced ID.
        b = len(prompts)
        self.args.prompt = len(prompts[0])
        self.args.steps = len(targets[0])
        assert self.args.steps <= len(self.events)
        assert all(len(row) == self.args.prompt for row in prompts)
        assert all(len(row) == self.args.steps for row in targets)
        initial = self.llm.enqueue

        def provide(items, *args, **kw):
            for item, ids in zip(items, prompts, strict=True):
                item["prompt_token_ids"][:] = ids
            return initial(items, *args, **kw)

        with patch.object(self.llm, "enqueue", provide):
            record, _, raw = self.request(arm, b, targets, diagnostic=True)
        assert raw.shape == (self.args.steps, b, 248320)
        return record["history"], raw


def digest(x):
    return sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def metrics(reference, test, prompt):
    result = check.compare(reference, test, prompt)
    # Compute the 90% predicate in FP32 and count both tie and non-tie flips.
    dx = reference.argmax(-1) != test.argmax(-1)
    p = reference.float().softmax(-1).amax(-1)
    high = p > 0.9
    parts = reference.topk(2).values
    ties = parts[:, :, 0] == parts[:, :, 1]
    result.update(
        high=(dx & high).sum(-1).tolist(),
        high_reference=high.sum(-1).tolist(),
        ties=(dx & ties).sum(-1).tolist(),
    )
    return result


def datasets(s, a):
    ref = HERE.parent / "runs/teacher_ref"
    for name, p, t in suites(s.llm.get_tokenizer(), False, False):
        if name.startswith("text_") and len(p) in a.batches:
            assert fingerprint(p, t) == (ref / (name + ".sha256")).read_text().strip()
            yield name, p, t
    if a.history:
        info = json.loads((HERE / (a.history + "_tokens.json")).read_bytes())
        for key, t in info.items():
            b, n = map(int, key.split("/"))
            if b in a.batches and (a.all or n in [16 // b, 32]):
                p = [
                    [32 + (101 + i * 197 + j * 7) % 18000 for j in range(n)]
                    for i in range(b)
                ]
                yield f"ids_{b}_{n}", p, t


def evaluate(s, emit, name, p, t):
    history, stock = s.replay("stock", p, t)
    fixed = None
    expected = torch.tensor(t, device="cpu").T
    n = len(p[0])
    h = sha256(json.dumps([p, t], separators=(",", ":")).encode()).hexdigest()

    def save(arm, i, raw, **data):
        emit(
            "result",
            case=name,
            prompt=n,
            steps=len(t[0]),
            batch=len(p),
            arm=arm,
            i=i,
            history=history,
            digest=h,
            sha=digest(raw),
            dtype=str(raw.dtype),
            numel=raw.numel(),
            hits=raw.argmax(-1).eq(expected).tolist()
            if name.startswith("text")
            else None,
            **data,
        )

    save("stock", 0, stock)
    for arm in ["ordered", "dpp", "throughput", "chunk4", "worker"]:
        for i, which in enumerate([arm, "stock" if arm == "worker" else arm]):
            token_digest, raw = s.replay(which, p, t)
            assert token_digest == history and torch.equal(raw[0], stock[0])
            if i == 0:
                first = raw
                if arm == "ordered":
                    fixed = raw
                vs_stock = metrics(stock, raw, n)
                vs_ordered = (
                    metrics(fixed, raw, n) if arm in ("chunk4", "dpp") else None
                )
                save(arm, i, raw, vs_stock=vs_stock, vs_ordered=vs_ordered)
                print(
                    name,
                    arm,
                    "rows",
                    sum(vs_stock["rows"]),
                    "top",
                    sum(vs_stock["top"]),
                    "vs ordered",
                    None if not vs_ordered else sum(vs_ordered["top"]),
                    flush=True,
                )
            else:
                repeat = metrics(first, raw, n)
                save(arm, i, raw, repeat=repeat)
                print(name, arm, "repeat", sum(repeat["rows"]), flush=True)
                del first
            del raw


def main(a):
    torch.set_num_threads(4)
    variant, hashes = dpp.load()

    def emit(stage, **record):
        print(
            json.dumps({"stage": stage, **record}, allow_nan=False),
            file=out,
            flush=True,
        )
        if stage != "result":
            print(stage, str(record)[:480], flush=True)

    assert os.getenv("KV_DTYPE") == "bfloat16"
    with (HERE / (a.tag + ".jsonl")).open("x") as out:
        emit(
            "options",
            args=vars(a),
            kernels=hashes,
            files={
                name: sha256((HERE / name).read_bytes()).hexdigest()
                for name in (
                    "check.py",
                    "extended.py",
                    "dpp.py",
                    "plan.json",
                    "run_extended.sh",
                )
            },
            model=check.Path(os.environ["MODEL_PATH"]).name,
            torch=torch.__version__,
            vllm=check.vllm.__version__,
        )
        s = Controls(a, emit, variant)
        with torch.inference_mode(), s.install():
            s.prepare()
            s.validate()
            cfg = s.llm.llm_engine.vllm_config
            emit(
                "ready",
                cache=str(cfg.cache_config.cache_dtype),
                dtype=str(cfg.model_config.dtype),
                mode=str(cfg.compilation_config.cudagraph_mode),
                qsa="qsa_sparse_paged_attention",
            )
            tests = list(datasets(s, a))
            for name, p, t in tests:
                evaluate(s, emit, name, p, t)
        emit("complete", cases=len(tests))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--history")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--reverse", action="store_true")
    ap.set_defaults(profile=False, warm=1, steps=34)
    main(ap.parse_args())
