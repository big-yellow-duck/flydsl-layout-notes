"""Offline vLLM inference and routes. Source env.sh in the routing directory."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import vllm
from capture import Trace
from engine import BASE, INT4, Controller
from prompts import encode, tokenizer
from vllm import SamplingParams
from weights import Store

PLAN = Path("inputs/plan.json")


def version():
    import vllm._C_stable_libtorch as dense
    import vllm._moe_C_stable_libtorch as moe
    from vllm import envs

    native = json.loads(Path("results/native.json").read_text())
    assert envs.VLLM_ROCM_USE_SKINNY_GEMM and hasattr(torch.ops._rocm_C, "wvSplitK")
    assert "vllm._rocm_C" not in sys.modules
    for lib in (dense, moe):
        p = Path(lib.__file__)
        with p.open("rb") as f:
            assert (
                native["extensions"][p.name]
                == hashlib.file_digest(f, "sha256").hexdigest()
            )
    path = Path(vllm.__file__).resolve().parents[1]
    rev = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "commit": rev,
        "build": native["extensions"],
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "model": BASE.name,
        "int4_revision": INT4.name,
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
    }


def pilot(tok):
    ps = [
        {"uid": f"check-{i}", "domain": "check", "input_ids": encode(tok, q)}
        for i, q in enumerate(
            (
                "What is the capital of Japan? Answer in one word.",
                "Compute 17 + 26. Only give the number.",
                "In Python write a one-line function named square that returns x squared.",
            )
        )
    ]
    return {"tag": "pilot", "kind": "check", "cap": 32, "prompts": ps}


def generate(engine, cohort, meta, path, tok=None):
    tag = cohort["tag"]
    prompts = cohort["prompts"]
    opts = SamplingParams(
        temperature=0.0,
        max_tokens=cohort["cap"],
        detokenize=False,
        stop_token_ids=[248046, 248044],
        ignore_eos=False,
    )
    trace = Trace(tag)
    engine.trace = trace
    print(
        "BEGIN",
        tag,
        engine.store.mode,
        len(prompts),
        "requests",
        sum(len(p["input_ids"]) for p in prompts),
        "inputs",
        time.strftime("%T"),
        flush=True,
    )
    try:
        results = engine.llm.generate(
            [{"prompt_token_ids": p["input_ids"]} for p in prompts],
            sampling_params=opts,
            use_tqdm=False,
        )
    finally:
        engine.trace = None
    if tok:
        for r in results[:3]:
            print(
                r.request_id, repr(tok.decode(r.outputs[0].token_ids))[:220], flush=True
            )
    data, report = trace.finish(
        results,
        prompts,
        path,
        dict(
            **meta,
            mode=engine.store.mode,
            kind=cohort["kind"],
            cap=cohort["cap"],
            weight_checks=engine.store.checks,
        ),
    )
    print(
        "END",
        tag,
        "peak",
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reserved",
        round(torch.cuda.memory_reserved() / 2**30, 2),
        "GiB",
        flush=True,
    )
    return data, report


def replay_groups(plan, root, budget, seqs):
    """Keep whole causal histories. Group them into teacher-forced forwards."""
    pending = []
    total = 0
    j = 0
    for c in plan:
        tag = c["tag"]
        meta = json.loads((root / f"{tag}.json").read_text())
        with np.load(root / f"{tag}.npz") as dump:
            req = dump["req"]
            tok = dump["tok"]
            if "repeat" in dump:
                keep = ~dump["repeat"]
                req = req[keep]
                tok = tok[keep]
        for k, p in enumerate(meta["requests"]):
            ids = tok[req == k]
            assert hashlib.sha256(ids.tobytes()).hexdigest() == p["input_sha256"]
            # A single long history can span multiple prefill steps. Never
            # split it into independent prompts, which would lose causal state.
            if pending and (total + len(ids) > budget or len(pending) >= seqs):
                yield {
                    "tag": f"pair-{j:03d}",
                    "kind": "pair",
                    "cap": 1,
                    "prompts": pending,
                }
                pending = []
                total = 0
                j += 1
            pending.append(
                {
                    "uid": p["uid"],
                    "domain": p["domain"],
                    "source": tag,
                    "source_request": k,
                    "original_prompt": p["prompt_tokens"],
                    "input_ids": ids.tolist(),
                }
            )
            total += len(ids)
    if pending:
        yield {"tag": f"pair-{j:03d}", "kind": "pair", "cap": 1, "prompts": pending}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("int4", "bf16"), default="int4")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--tags", nargs="+")
    ap.add_argument("--kinds", nargs="+", default=["main", "long", "sensitivity"])
    ap.add_argument("--pair", action="store_true")
    ap.add_argument(
        "--from-full",
        action="store_true",
        help="Replay the high-effort response histories, including post-thinking answers.",
    )
    ap.add_argument(
        "--both",
        action="store_true",
        help="Replay identical batches first with W4, then with BF16",
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--limit", type=int, default=9216)
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--kv-mib", type=int, default=8192)
    ap.add_argument("--stop-after", type=int)
    args = ap.parse_args()
    if args.both:
        assert args.pair and args.mode == "int4" and not args.out and not args.pilot
    if args.from_full:
        assert args.pair and not args.pilot
        if args.limit == 9216:
            args.limit = 69632
        if args.kv_mib == 8192:
            args.kv_mib = 11264
    meta = version()
    tok = tokenizer()
    plan = [p for p in json.loads(PLAN.read_text()) if p["kind"] in args.kinds]
    prefix = "full-pair-" if args.from_full else "pair-"
    if args.pair:
        source = Path("runs/full") if args.from_full else Path("runs/int4")
        if args.from_full:
            plan = json.loads(Path("inputs/full-plan.json").read_text())
        manifest = hashlib.sha256()
        for c in plan:
            manifest.update((source / (c["tag"] + ".json")).read_bytes())
        meta["source_sha256"] = manifest.hexdigest()
        plan = list(replay_groups(plan, source, args.budget, args.seqs))
        assert (
            plan
            and max(len(p["input_ids"]) for c in plan for p in c["prompts"])
            < args.limit
        )
    if args.tags:
        plan = [p for p in plan if p["tag"] in args.tags]
        assert len(set(args.tags)) == len(plan)
    if args.cap:
        assert args.out and not args.pair
        for c in plan:
            c["cap"] = args.cap if c["kind"] != "long" else 1
    if args.pilot:
        plan = [pilot(tok)]
    out = args.out or Path("runs") / ((prefix if args.pair else "") + args.mode)
    run = {
        "limit": args.limit,
        "step": args.budget,
        "seqs": args.seqs,
        "cache_mib": args.kv_mib,
    }
    meta["config"] = run
    todo = []
    for c in plan:
        dest = out / c["tag"]
        if dest.with_suffix(".json").exists() and not args.pilot:
            old = json.loads(dest.with_suffix(".json").read_text())
            assert old["mode"] == args.mode and old["cap"] == c["cap"]
            if args.pair:
                assert old["source_sha256"] == meta["source_sha256"]
            assert old["config"] == run and old["commit"] == meta["commit"]
            assert [p["uid"] for p in old["requests"]] == [
                p["uid"] for p in c["prompts"]
            ]
            assert (
                old["plan_sha256"] == meta["plan_sha256"]
                and old["build"] == meta["build"]
            )
            assert dest.with_suffix(".npz").exists()
        else:
            todo.append(c)
    if args.stop_after:
        todo = todo[: args.stop_after]
    if args.both:
        assert len(todo) == len(plan), (
            "Use --mode bf16 --pair to resume interrupted controls"
        )
    if not todo:
        print("All requested cohorts are complete")
        return
    print("Running", len(todo), "cohorts", meta, flush=True)
    store = Store(args.mode)
    engine = Controller(store)
    engine.init(**run)
    if args.mode == "int4" and not args.pair:
        todo.sort(
            key=lambda c: (
                0
                if c["tag"] == "mix08-0"
                else 1
                if c["kind"] == "long"
                else 2
                if c["tag"].startswith("mix32")
                else 3
            )
        )
    for c in todo:
        generate(
            engine,
            c,
            meta,
            None if args.pilot else out / c["tag"],
            tok if args.preview or args.pilot else None,
        )
    if args.both:
        assert engine.trace is None
        store.use_original_experts()
        bf16_out = Path("runs") / (prefix + "bf16")
        for c in todo:
            path = bf16_out / c["tag"]
            assert not path.with_suffix(".json").exists()
            _, report = generate(engine, c, meta, path)
            assert report["weight_checks"]["bf16_staged_tensors_sampled"] == 80
            first = json.loads((out / (c["tag"] + ".json")).read_text())
            assert report["steps"] == first["steps"]
            with (
                np.load(path.with_suffix(".npz")) as bf,
                np.load(out / (c["tag"] + ".npz")) as w4,
            ):
                for k in ("offsets", "tok", "pos", "req"):
                    assert np.array_equal(bf[k], w4[k])
            assert first["requests"] and len(report["requests"]) == len(
                first["requests"]
            )
            for p, q in zip(first["requests"], report["requests"]):
                assert p["input_sha256"] == q["input_sha256"]
    print("ALL_DONE", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    main()
