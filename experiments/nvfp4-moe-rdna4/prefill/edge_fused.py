"""Stress last-arrival epilogues with changed routes and reused buffers."""

import argparse
from pathlib import Path

import torch
from common import (
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    load,
    matched_inputs,
)
from compare import reference, replay_inputs
from confirm import decisions
from screen_candidates import clean, compiled
from tune import incompatible, rows


def stress(module, shape, case, choices, count, *, strict_control=True):
    x, banks, wt, ids, act, _, _ = case
    out = torch.empty_like(x)
    # A duplicate valid expert, negatives, ids >= E, skipped tokens, and no work.
    original = (wt.clone(), ids.clone())
    alternate = replay_inputs(case)
    valid = torch.zeros_like(ids)
    valid[::2] = shape[2] - 1
    same = x, banks, wt.flip(1), valid, act, None, None
    empty = x, banks, wt, torch.full_like(ids, -1), act, None, None
    cases = (case, alternate, same, empty)
    targets = [reference(v, module) for v in cases[:3]] + [torch.zeros_like(x)]
    routes = [original, alternate[2:4], same[2:4], (original[0], empty[3])]
    baseline = {}
    results = []
    for j, plan in enumerate(choices):
        wt.copy_(original[0])
        ids.copy_(original[1])
        cfg = module.Plan(*plan)
        ws = {
            key: torch.empty(dims, dtype=dtype, device=x.device)
            for key, dims, dtype in module._workspace_spec(shape, cfg)
        }

        def call(cfg=cfg, ws=ws):
            module.moe_nvfp4(
                x,
                *banks[0],
                wt,
                ids,
                activation=act,
                config=cfg,
                out=out,
                workspace=ws,
            )

        graph = capture(call)
        checks = []
        equal = []
        for step in range(count):
            kind = (0, 1, 2, 3, 1, 0)[step % 6]
            wt.copy_(routes[kind][0])
            ids.copy_(routes[kind][1])
            # Force both stale counters and stale results to be observable.
            out.fill_(float("nan"))
            for key, buf in ws.items():
                if key.startswith(
                    ("gate_done", "down_done", "parts", "mid", "sm", "back")
                ):
                    buf.view(torch.uint8).fill_(255)
            graph.replay()
            try:
                summary = error(out, targets[kind])
                if kind == 3 and summary["max_abs"] != 0:
                    raise AssertionError("A token with no live experts must give zero")
                checks.append(summary)
            except AssertionError as exc:
                checks.append({"step": step, "kind": kind, "error": str(exc)[:280]})
                if not j and strict_control:
                    raise
                break
            if not j and kind not in baseline:
                baseline[kind] = out.clone()
            equal.append(torch.equal(out, baseline[kind]) if kind in baseline else None)
        results.append({"plan": plan, "checks": checks, "equal": equal})
    wt.copy_(original[0])
    ids.copy_(original[1])
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("sweep", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", nargs="+", choices=list(SHAPES), default=list(SHAPES))
    p.add_argument(
        "--ms", type=int, nargs="+", default=[1024, 512, 2048, 4096, 8192, 256]
    )
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--offset", type=int, default=401)
    p.add_argument(
        "--isa",
        type=Path,
        help="Only check candidates admitted by the compile-time screen.",
    )
    args = p.parse_args()
    assert args.count >= 6
    header = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "base": digest(args.base),
        "device": device(),
        "sweep": digest(args.sweep),
        "count": args.count,
        "offset": args.offset,
    }
    allowed = None
    if args.isa:
        header["isa"] = digest(args.isa)
        allowed = clean(args.isa, args.source, args.sweep, args.base)
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    table = decisions(args.base)
    mod = load(args.source)
    propose = load(args.sweep).options
    for model in args.models:
        h, i, e, top = SHAPES[model]
        for m in args.ms:
            if (model, m) in done:
                continue
            plans = [
                p
                for p in propose(table, model, m)
                if not incompatible(SHAPES[model], p)
                and (
                    allowed is None
                    or all(
                        compiled(allowed, model, j == 0, t, p[1])
                        for j, t in enumerate(p[:2])
                    )
                )
            ]
            if not plans:
                continue
            case = matched_inputs(model, m, mib=1, offset=args.offset)
            r = stress(
                mod, (m, h, e, i, top), case, [table[model, m][1], *plans], args.count
            )
            append(args.out, {"model": model, "m": m, "runs": r, "seed": case[-1]})
            ok = sum(all("error" not in c for c in v["checks"]) for v in r)
            exact = sum(len(v["equal"]) == args.count and all(v["equal"]) for v in r)
            print(model, m, len(r), "passed", ok, "bitwise", exact, flush=True)
            del case
            if ok != len(r):
                print([s["checks"][-1] for s in r if "error" in s["checks"][-1]][:2])
                raise RuntimeError("Failed route or counter replay")


if __name__ == "__main__":
    main()
