"""Repeat BF16 M8 FULL graphs matching the APU's native stagger and HIP activation."""

import argparse
import contextlib
import json
import os
from collections import Counter
from hashlib import sha256
from unittest.mock import patch

import torch
from integration import shared
from shared_mlp import wide

from shared_determinism import check, extended, m8_native, m8_variant

HERE = check.HERE
KINDS = ("stock", "native", "ascending", "approx")
FILE_NAMES = (
    "m8_graph.py",
    "m8_variant.py",
    "m8_native.py",
    "m8_reference.py",
    "m8_order.py",
    "check.py",
    "extended.py",
    "plan.json",
    "run_m8.sh",
    "../graph_dual.py",
    "../../integration/shared.py",
)


class Session(check.Trial):
    replay = extended.Controls.replay

    def __init__(self, a, emit, variant):
        super().__init__(a, emit)
        self.arms = (
            "stock",
            "native",
            "ascending",
            "approx",
            "worker",
            "native2",
            "ascending2",
            "approx2",
        )
        self.calls = Counter()
        self.variant = variant

    def enable(self, name):
        self.active = self.policy(name)
        super().enable(name)

    @contextlib.contextmanager
    def install(self):
        def build(rows, kind, compiled):
            assert list(rows) == [8] and kind in KINDS[1:] and not compiled
            assert self.shared.activation_mode == "hip"
            pair = tuple(
                shared.MatrixPlan(m8_native.make(up, kind != "ascending"))
                for up in (True, False)
            )
            return {(8, 1024, 2048, 2112): pair}

        def module():
            assert self.active in KINDS[1:]
            return wide if self.active == "approx" else self.variant

        def ready(device, shape, plan):
            assert shape == (8, 1024, 2048, 2112)
            return all(
                (device, 8, stride, up, entry.params) in module()._COMPILED
                for entry, stride, up in ((plan[0], 2112, True), (plan[1], 512, False))
            )

        def apply(plan, x, w, g, d, activation):
            backend = module()
            if torch.cuda.is_current_stream_capturing():
                self.calls[self.active] += 1
            h, _ = backend.checked(True, (x, w, g), plan[0].params)
            scalar = shared._scale(x, g)
            return backend.checked(False, (h, d, scalar), plan[1].params)

        with (
            patch.object(check, "KINDS", KINDS),
            patch.object(check, "make_plan", build),
            patch.object(shared, "_run", apply),
            patch.object(shared, "_compiled", ready),
            super().install(),
        ):
            yield


def evaluate(s, emit, name, p, t, prior):
    n = len(p[0])
    h = sha256(json.dumps([p, t], separators=(",", ":")).encode()).hexdigest()
    assert h == prior["digest"]
    for kind in KINDS:
        twin = "worker" if kind == "stock" else kind + "2"
        for i, which in enumerate((kind, kind, twin)):
            history, raw = s.replay(which, p, t)
            assert history == prior["history"]
            sha = extended.digest(raw)
            if kind == "stock" and i == 0:
                stock = raw
                assert sha == prior["sha"], "Cold-start stock mismatch"
            assert torch.equal(raw[0].view(torch.int16), stock[0].view(torch.int16))
            if i == 0:
                first = raw
                compare = extended.metrics(stock, raw, n)
                print(
                    name,
                    kind,
                    "vs stock",
                    sum(compare["rows"]),
                    sum(compare["top"]),
                    flush=True,
                )
            else:
                compare = check.compare(first, raw, n)
                print(name, kind, i, "vs first", sum(compare["rows"]), flush=True)
            emit(
                "result",
                case=name,
                prompt=n,
                steps=len(t[0]),
                batch=len(p),
                arm=which,
                policy=kind,
                i=i,
                history=history,
                digest=h,
                sha=sha,
                dtype=str(raw.dtype),
                numel=raw.numel(),
                compare=compare,
            )


def main(a):
    torch.set_num_threads(4)
    mod, hashes = m8_variant.load()
    ref = [
        json.loads(r) for r in (HERE / "apu_dpp_bf16_a.jsonl").read_text().splitlines()
    ]
    prior = {
        v["case"]: v
        for v in ref
        if v["stage"] == "result"
        and v["arm"] == "stock"
        and v["i"] == 0
        and v["batch"] == 8
    }
    assert len(prior) == 6
    assert os.getenv("KV_DTYPE") == "bfloat16"

    def emit(stage, **row):
        print(
            json.dumps(dict(stage=stage, **row), allow_nan=False), file=out, flush=True
        )
        if stage != "result":
            print(stage, str(row)[:288], flush=True)

    with (HERE / (a.tag + ".jsonl")).open("x") as out:
        emit(
            "options",
            args=vars(a),
            kernels=hashes,
            files={
                name: sha256((HERE / name).read_bytes()).hexdigest()
                for name in FILE_NAMES
            },
            model=check.Path(os.environ["MODEL_PATH"]).name,
            torch=torch.__version__,
            vllm=check.vllm.__version__,
        )
        s = Session(a, emit, mod)
        with torch.inference_mode(), s.install():
            s.prepare()
            assert s.calls == Counter({k: 80 for k in KINDS[1:]})
            cfg = s.llm.llm_engine.vllm_config
            emit(
                "ready",
                cache=str(cfg.cache_config.cache_dtype),
                dtype=str(cfg.model_config.dtype),
                mode=str(cfg.compilation_config.cudagraph_mode),
                qsa="qsa_sparse_paged_attention",
                calls=dict(s.calls),
            )
            tests = list(extended.datasets(s, a))
            assert len(tests) == 6
            for name, p, t in tests:
                evaluate(s, emit, name, p, t, prior[name])
        emit("complete", cases=len(tests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--reverse", action="store_true")
    parser.set_defaults(
        profile=False,
        warm=1,
        steps=34,
        batches=[8],
        all=True,
        history="apu_shared_bf16_a",
    )
    main(parser.parse_args())
