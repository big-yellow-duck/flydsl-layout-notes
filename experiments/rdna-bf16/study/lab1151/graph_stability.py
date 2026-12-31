"""Locate the first repeatability failure under one vLLM worker.

Use one common prefill and force identical tokens for every full graph.
Every request gets a reset prefix cache. Save aggregate differences only.
The short strict timing test in graph_dual remains a separate experiment.
"""

import argparse
import csv
import json
import os

import torch

from graph_dual import ROOT, Session


def compare(b, n, history, kind, ref, out):
    assert out.shape == ref.shape and out.shape[1] == b
    for t, (expected, actual) in enumerate(zip(ref, out)):
        x, y = expected.float(), actual.float()
        diff = x != y
        changed = int(diff.sum())
        disagree = x.argmax(-1) != y.argmax(-1)
        delta = (x - y).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-12)
        prob = x.softmax(dim=-1)
        mass = (prob - y.softmax(dim=-1)).abs().sum(-1) * 0.5
        yield dict(
            kv=os.environ.get("KV_DTYPE", "bfloat16"),
            batch=b,
            prompt=n,
            history=history,
            kind=kind,
            step=t,
            position=n - 1 + t,
            changed=changed,
            rows=int(diff.any(-1).sum()),
            elements=x.numel(),
            argmax=int(disagree.sum()),
            high=int((disagree & (prob.amax(-1) > 0.9)).sum()),
            max_rel=float(delta.max()),
            max_tv=float(mass.max()),
            max_abs=float((x - y).abs().max()),
        )


def study(session, f):
    writer = None
    args = session.args
    cases = {}
    previous = (
        json.loads((ROOT / "runs" / (args.replay + "_tokens.json")).read_bytes())
        if args.replay
        else {}
    )
    for b in args.batches:
        for n in sorted(set(args.lengths + [16 // b])):
            args.prompt = n
            case = f"{b}/{n}"
            forced = previous[case] if args.replay else None
            result, tokens, reference = session.request(
                "stock", b, forced, diagnostic=True
            )
            assert not args.replay or forced == tokens
            cases[case] = tokens
            w = None
            for trial, arm in enumerate(
                ("stock", "repeat", "stock", "worker", "worker", "repeat")
            ):
                record, _, out = session.request(arm, b, tokens, diagnostic=True)
                assert record["history"] == result["history"]
                kind = f"base_{arm}_{trial}"
                control = reference
                if arm == "worker":
                    if w is not None:
                        control = w
                        kind = "worker_repeat"
                    else:
                        w = out
                rows = list(compare(b, n, record["history"], kind, control, out))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(
                    b,
                    n,
                    kind,
                    next((r["position"] for r in rows if r["changed"]), None),
                    sum(r["argmax"] for r in rows),
                    max(r["max_tv"] for r in rows),
                    flush=True,
                )
                del out, control
            del reference, w
    with (ROOT / "runs" / (args.tag + "_tokens.json")).open("x") as handle:
        json.dump(cases, handle)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("--replay", help="Reuse generated tokens from this prior study")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--lengths", type=int, nargs="+", default=[16, 31, 32, 33, 64, 128])
    ap.add_argument("--steps", type=int, default=36)
    ap.set_defaults(reverse=False, profile=False, warm=3)
    args = ap.parse_args()
    assert (
        args.warm < args.steps
        and 1 <= min(args.batches) <= max(args.batches) <= 8
        and min(args.lengths) >= 2
    )
    torch.set_num_threads(1)
    s = Session(args)
    with (
        torch.inference_mode(),
        s.install(),
        (ROOT / "runs" / (args.tag + ".csv")).open("x") as out,
    ):
        s.prepare()
        study(s, out)


if __name__ == "__main__":
    main()
