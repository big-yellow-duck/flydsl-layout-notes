"""Compare next-token predictions on fixed text for the captured APU release.

Run outside the timing tests. The same model, held prompts, sampler and BF16
attention feed each arm. FULL tests switch graph banks after a common prefill.
PIECEWISE tests vary prefill only, leaving FULL decode at the stock setting.
"""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.v1.worker.gpu.sample.sampler import Sampler

import graph_dual
import teacher
from compare_release import Full, Segments, hash_file, raw_sha

DUPLICATES = (
    ("stock", "repeat"),
    ("independent", "independent2"),
    ("worker", "worker2"),
)


def capture(test, arm, prompts, targets):
    full = test.args.mode == "full"
    b = len(prompts)
    n = sum(map(len, prompts))
    test.select("common" if full else arm)
    test.rows = []
    # Count actual model graph invocations. These durations are never reported.
    test.timer = None if full else test.events
    tick = 0
    step = test.llm.llm_engine.step
    sampler = Sampler.__call__

    def record(*args, **kw):
        nonlocal tick
        tick += 1
        return sampler(*args, **kw)

    def advance():
        if tick == 1:
            if full:
                test.select(arm)
                test.timer = test.events
            else:
                test.timer = None
                test.select("common")
        return step()

    try:
        with (
            patch.object(Sampler, "__call__", record),
            patch.object(test.llm.llm_engine, "step", advance),
        ):
            scores = teacher.capture(test.llm, prompts, targets)
        assert tick == len(targets[0]) == scores.size(1) and b == scores.size(0)
        if full:
            width = test.capture_rows[b]
            assert test.rows == [width] * (tick - 1), (arm, test.rows)
        else:
            width = test.capture_rows[n]
            expected = test.layouts[width][0]
            assert test.rows == [(arm, width, i) for i in range(expected)], (
                arm,
                test.rows,
            )
        return scores
    finally:
        test.timer = None


def run(test, out):
    args = test.args
    full = args.mode == "full"
    test.prepare()
    test.receipt.update(
        purpose="fixed_text",
        revision=teacher.REV,
        varying="full_decode" if full else "piecewise_prefill",
        matched_prefill="common" if full else None,
        matched_decode=None if full else "common",
        scripts={
            Path(f).name: hash_file(Path(f)) for f in (__file__, teacher.__file__)
        },
    )
    test.receipt["clock"] = None
    tokenizer = test.llm.get_tokenizer()
    docs = teacher.passages(tokenizer)
    writer = None
    for n in args.batches if full else args.rows:
        b = n if full else 1
        prefix = args.prefix if full else n
        assert 2 <= prefix <= 64 and args.steps <= 32
        offset = b - 1 if full else 15
        for j in range(args.groups):
            rows = [docs[(offset + i + 8 * j) % len(docs)] for i in range(b)]
            prompts = [r[64 - prefix : 64] for r in rows]
            targets = [r[64 : 64 + args.steps] for r in rows]
            fingerprint = teacher.fingerprint(prompts, targets)
            suite = f"{args.mode}_{n}_{j}"
            for arm, duplicate in DUPLICATES:
                values = capture(test, arm, prompts, targets)
                digest = raw_sha(values)
                other = capture(test, duplicate, prompts, targets)
                recaptured = raw_sha(other)
                assert recaptured == digest, (suite, arm, "recapture mismatch")
                assert values.dtype in (torch.float32, torch.bfloat16)
                del other
                if arm == "stock":
                    baseline = values
                    prefill = raw_sha(values[:, :1])
                elif full:
                    assert prefill == raw_sha(values[:, :1]), (
                        suite,
                        arm,
                        "prefill mismatch",
                    )
                changed = (
                    (values.view(torch.int32) != baseline.view(torch.int32))
                    if values.dtype == torch.float32
                    else (values.view(torch.int16) != baseline.view(torch.int16))
                )
                changes = changed.sum(-1).tolist()
                del changed
                keep = 1 if full else 0
                different = sum(sum(v[keep:]) for v in changes)
                info = {
                    "suite": suite,
                    "arm": arm,
                    "recapture": duplicate,
                    "repeated": recaptured,
                    "prefill": raw_sha(values[:, :1]),
                    "logits": digest,
                    "stock": raw_sha(baseline),
                    "inputs": fingerprint,
                    "dtype": str(values.dtype),
                    "shape": list(values.shape),
                    "prefix": prefix,
                    "width": test.capture_rows[n],
                    "first": keep,
                    "replay_count": len(test.rows),
                    "changed": different,
                }
                if arm != "stock":
                    counts = [0, 0, 0]
                    for r in teacher.compare(suite, baseline, values, prompts, targets):
                        if r["step"] < keep:
                            continue
                        r.update(
                            arm=arm,
                            changed=changes[r["seq"]][r["step"]],
                            inputs=fingerprint,
                        )
                        if writer is None:
                            writer = csv.DictWriter(
                                out, fieldnames=list(r), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(r)
                        counts[0] += 1 - r["match"]
                        counts[1] += r["stock_hit"]
                        counts[2] += r["test_hit"]
                    info.update(choices=counts[0], stock_hits=counts[1], hits=counts[2])
                    print(
                        suite,
                        arm,
                        different,
                        "different logits",
                        "choices and hits",
                        counts,
                        flush=True,
                    )
                out.flush()
                test.receipt["checks"].append(info)
                test.save()
                del values
            del baseline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("full", "piecewise"))
    p.add_argument("tag")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--rows", type=int, nargs="+", default=[3, 5, 8, 16])
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--groups", type=int, choices=[1, 2], default=1)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--require", nargs="+", default=[])
    p.add_argument("--comparator", choices=["release", "ablation"], default="release")
    p.add_argument("--exclude", nargs="+", default=["shared_mlp"])
    p.set_defaults(profile=False, quality_only=True)
    args = p.parse_args()
    assert (
        sorted(set(args.batches)) == args.batches
        and 1 <= min(args.batches) <= max(args.batches) <= 8
    )
    assert (
        sorted(set(args.rows)) == args.rows
        and 1 < min(args.rows) <= max(args.rows) <= 16
    )
    assert 2 <= args.steps <= 32
    torch.set_num_threads(4)
    test = (Full if args.mode == "full" else Segments)(args)
    path = graph_dual.ROOT / "runs" / (args.tag + ".text.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), test.install(), path.open("x") as out:
        run(test, out)


if __name__ == "__main__":
    main()
