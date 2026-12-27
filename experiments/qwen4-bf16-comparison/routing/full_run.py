"""Capture complete Qwen4 thinking-mode generation, including tokens after </think>."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from capture import LAYERS, TOPK, Trace
from engine import Controller
from full_prompts import END_THINK, LIMIT, ROOT
from run import version
from vllm import SamplingParams
from weights import Store

MODE = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_tokens": LIMIT,
}
PHASES = ["prefill", "reasoning", "delimiter", "answer", "no_delimiter"]
EOS = (248046, 248044)
DEST = Path("runs/full")


class LongTrace(Trace):
    """Spill verified step chunks so peak RAM is independent of response length."""

    def __init__(self, tag):
        super().__init__(tag)
        scratch = DEST / "scratch"
        scratch.mkdir(exist_ok=True, parents=True)
        self.scratch = Path(tempfile.mkdtemp(prefix=tag + "-", dir=scratch))
        self.chunks = []
        self.total = 0
        self.nsteps = 0
        self.closers = set()
        self.after = 0
        self.mark = time.monotonic()

    def flush(self):
        super().flush()
        s = self.steps[-1]
        self.nsteps += 1
        self.total += s["n"]
        self.after += sum(int(i) in self.closers for i in s["req"])
        self.closers.update(map(int, s["req"][s["tok"] == END_THINK]))
        if self.nsteps == 1 or time.monotonic() - self.mark >= 60:
            self.mark = time.monotonic()
            print(
                "FULL",
                self.tag,
                "step",
                self.nsteps,
                "M",
                s["n"],
                "tokens",
                self.total,
                "begun",
                len(self.vocab),
                "closed",
                len(self.closers),
                "after-close rows",
                self.after,
                "max live position",
                int(s["pos"].max()),
                time.strftime("%T"),
                flush=True,
            )
        if len(self.steps) >= 192 or sum(r["n"] for r in self.steps) >= 16384:
            self.spill()

    def spill(self):
        if not self.steps:
            return
        part = self.scratch / f"{len(self.chunks):05d}.npz"
        arrays = {
            k: np.concatenate([s[k] for s in self.steps], axis=0)
            for k in ("req", "pos", "tok", "ids", "weights")
        }
        np.savez(
            part, **arrays, sizes=np.asarray([s["n"] for s in self.steps], np.int32)
        )
        self.chunks.append(part)
        self.steps.clear()

    def finalize(self, results, prompts, meta):
        self.spill()
        assert self.step is None and len(results) == len(prompts) == len(self.vocab)
        x = {k: np.empty(self.total, dtype=np.int32) for k in ("req", "pos", "tok")}
        shape = (self.total, LAYERS, TOPK)
        for k, dtype in [("ids", np.uint8), ("weights", np.float32)]:
            x[k] = np.memmap(
                self.scratch / (k + ".bin"), mode="w+", dtype=dtype, shape=shape
            )
        sizes = []
        start = 0
        for f in self.chunks:
            with np.load(f) as part:
                lens = part["sizes"]
                sizes.extend(lens)
                stop = start + int(lens.sum())
                for k, array in x.items():
                    array[start:stop] = part[k]
                start = stop
        assert start == self.total and len(sizes) == self.nsteps
        x["offsets"] = np.cumsum([0] + sizes, dtype=np.int64)
        x["repeat"] = np.ones(self.total, dtype=bool)
        actual = {}
        # vLLM may recompute earlier positions under KV pressure. Every
        # recomputed input must match the original causal token at that position.
        for i in self.vocab.values():
            rows = np.flatnonzero(x["req"] == i)
            positions = x["pos"][rows]
            pos, at = np.unique(positions, return_index=True)
            assert np.array_equal(pos, np.arange(len(pos))) and (np.diff(at) > 0).all()
            tok = x["tok"][rows[at]]
            assert np.array_equal(tok[positions], x["tok"][rows])
            x["repeat"][rows[at]] = False
            digest = hashlib.sha256(tok.tobytes()).hexdigest()
            assert digest not in actual
            actual[digest] = i
        info = []
        remap = np.full(len(prompts), -1, dtype=np.int32)
        for j, (p, r) in enumerate(zip(prompts, results)):
            assert list(r.prompt_token_ids) == p["input_ids"]
            o = r.outputs[0]
            generated = list(o.token_ids)
            assert generated
            assert (o.finish_reason == "stop" and generated[-1] in EOS) or (
                o.finish_reason == "length" and len(generated) == LIMIT
            )
            full = np.array(p["input_ids"] + generated[:-1], np.int32)
            digest = hashlib.sha256(full.tobytes()).hexdigest()
            idx = actual.pop(digest)
            remap[idx] = j
            # Include the close marker separately. It predicts the first
            # answer token. A terminal sampled token is never a routed input.
            markers = [k for k, t in enumerate(generated) if t == END_THINK]
            cut = markers[0] if markers else None
            nthink = cut if cut is not None else 0
            nreply = max(0, len(generated) - 2 - cut) if cut is not None else 0
            details = {k: v for k, v in p.items() if k != "input_ids"}
            info.append(
                dict(
                    **details,
                    prompt_tokens=len(p["input_ids"]),
                    output_tokens=len(generated),
                    last_token=generated[-1],
                    finish=o.finish_reason,
                    input_sha256=digest,
                    close_index=cut,
                    close_count=len(markers),
                    reasoning_inputs=nthink,
                    answer_inputs=nreply,
                )
            )
        assert not actual and (remap >= 0).all()
        x["req"] = remap[x["req"]]
        n = np.array([p["prompt_tokens"] for p in info])[x["req"]]
        cut = np.array(
            [-1 if p["close_index"] is None else p["close_index"] for p in info]
        )[x["req"]]
        t = x["pos"] - n
        x["decode"] = t >= 0
        x["phase"] = np.select(
            [t < 0, cut < 0, t < cut, t == cut], [0, 4, 1, 2], default=3
        ).astype(np.uint8)
        assert np.all(x["tok"][x["phase"] == 2] == END_THINK)
        phase_counts = np.bincount(x["phase"][~x["repeat"]], minlength=len(PHASES))
        assert int(phase_counts.sum()) == sum(
            r["prompt_tokens"] + r["output_tokens"] - 1 for r in info
        )
        assert int(phase_counts[1]) == sum(r["reasoning_inputs"] for r in info)
        assert int(phase_counts[3]) == sum(r["answer_inputs"] for r in info)
        phase_counts = dict(zip(PHASES, map(int, phase_counts)))
        meta = dict(meta)
        report = dict(
            tag=self.tag,
            kind="full",
            mode=meta.pop("mode", "int4"),
            requests=info,
            checks=self.checks,
            tokens=self.total,
            steps=self.nsteps,
            decode_tokens=int(x["decode"].sum()),
            cap=LIMIT,
            phase_counts=phase_counts,
            repeated_inputs=int(x["repeat"].sum()),
            **meta,
        )
        path = DEST / self.tag
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, **x)
        tmp.replace(path.with_suffix(".npz"))
        tmp = path.with_suffix(".part.json")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(path.with_suffix(".json"))
        print(
            "VERIFIED FULL",
            self.tag,
            len(info),
            "requests",
            phase_counts,
            "recomputed",
            report["repeated_inputs"],
            "EOS",
            sum(p["finish"] == "stop" for p in info),
            self.checks,
            flush=True,
        )
        for k in ("ids", "weights"):
            del x[k]
            (self.scratch / (k + ".bin")).unlink()
        for chunk in self.chunks:
            chunk.unlink()
        self.scratch.rmdir()


def main():
    global DEST
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+")
    p.add_argument("--mode", choices=("int4", "bf16"), default="int4")
    p.add_argument("--seqs", type=int, default=64)
    p.add_argument("--kv-mib", type=int, default=11264)
    p.add_argument("--budget", type=int, default=8192)
    args = p.parse_args()
    DEST = Path("runs/full" if args.mode == "int4" else "runs/full-bf16")
    meta = version()
    meta["mode"] = args.mode
    plan = json.loads(ROOT.read_text())
    meta["full_plan_sha256"] = hashlib.sha256(ROOT.read_bytes()).hexdigest()
    meta["sampling"] = MODE
    meta["config"] = {
        "limit": 69632,
        "step": args.budget,
        "seqs": args.seqs,
        "cache_mib": args.kv_mib,
    }
    if args.tags:
        plan = [c for c in plan if c["tag"] in args.tags]
        assert len(plan) == len(set(args.tags))
    todo = []
    for c in plan:
        manifest = DEST / (c["tag"] + ".json")
        if manifest.exists():
            old = json.loads(manifest.read_text())
            assert (
                old["full_plan_sha256"] == meta["full_plan_sha256"]
                and old["sampling"] == MODE
                and old["config"] == meta["config"]
                and old["mode"] == args.mode
                and old["commit"] == meta["commit"]
            )
            assert (
                old["build"] == meta["build"] and manifest.with_suffix(".npz").exists()
            )
        else:
            todo.append(c)
    if not todo:
        return
    print("FULL_PLAN", meta, flush=True)
    engine = Controller(Store(args.mode))
    engine.init(**meta["config"])
    meta["weight_checks"] = engine.store.checks
    for c in todo:
        ps = c["prompts"]
        assert max(len(p["input_ids"]) for p in ps) + LIMIT <= meta["config"]["limit"]
        opts = [
            SamplingParams(
                **MODE, detokenize=False, seed=p["seed"], stop_token_ids=list(EOS)
            )
            for p in ps
        ]
        trace = LongTrace(c["tag"])
        print(
            "BEGIN FULL", c["tag"], len(ps), "requests", time.strftime("%T"), flush=True
        )
        engine.trace = trace
        try:
            results = engine.llm.generate(
                [{"prompt_token_ids": p["input_ids"]} for p in ps],
                sampling_params=opts,
                use_tqdm=False,
            )
        finally:
            engine.trace = None
        trace.finalize(results, ps, meta)
        print(
            "END FULL",
            c["tag"],
            "peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )
    print("ALL_FULL_DONE", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    main()
