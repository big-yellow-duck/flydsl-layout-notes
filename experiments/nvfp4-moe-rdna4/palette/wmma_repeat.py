"""Repeat first-pass WMMA winners against both their own and the latest controls."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from common import MOE, append, device, digest, lesson, load, matched_inputs, measure
from tune import restore

from cases import PLANS, ROOT, routes, verify, whole
from palettes import prepare_gate_palette
from recheck_tables import judge
from wmma_check import candidate, legal, options


def nominate(passes, source, fused, directory):
    """Use every surviving paired win. Do not transfer wins to other tile layouts."""
    plans = {}
    winning = defaultdict(dict)
    inputs = {}
    for suite, kernel in (("wmma", source), ("fused", fused)):
        path = ROOT / (suite + ".json")
        plans[suite] = json.loads(path.read_text())
        isa = directory / (suite + "-isa.jsonl")
        info, allowed = legal(isa)
        inputs[path.name] = digest(path)
        inputs[isa.name] = digest(isa)
        assert digest(kernel) == info["source"] and digest(path) == info["layouts"]
        for path in passes:
            if not path.name.startswith(suite + "-"):
                continue
            inputs[path.name] = digest(path)
            with path.open() as stream:
                meta = next(map(json.loads, stream))
                assert meta["candidate"] == info["source"] and meta["isa"] == digest(
                    isa
                )
                assert meta["original"] == PLANS["source"]
                for r in map(json.loads, stream):
                    for key, g, d in options(r["model"], r["m"], allowed):
                        if r["pairs"].get(key, {}).get("pass"):
                            winning[r["label"]][suite + "/" + key] = (suite, g, d)
    assert all(p.name in inputs for p in passes)
    return inputs, plans, dict(winning)


def evaluate(label, names, plans, base, modules, oracle, args):
    model, m = label.split("-")
    case = matched_inputs(model, int(m), mib=args.mib, offset=args.offset)
    _, banks, wt, ids, _, counts, seed = case
    targets = routes(case, oracle)
    tables = [tuple(prepare_gate_palette(g).entries for g in b[-2:]) for b in banks]
    controls = {suite: restore(p[label]) for suite, p in plans.items() if label in p}
    aliases = {
        k: next(a for a, b in controls.items() if b == v) for k, v in controls.items()
    }
    checks = []
    us = defaultdict(list)
    failed = {}

    def capture(name):
        if name in controls:
            return whole(model, case, base.Plan(*controls[name]), source=base)
        suite, g, d = names[name]
        return candidate(modules[suite], case, model, controls[suite], tables, g, d)

    order = list(dict.fromkeys(aliases.values())) + list(names)
    for trial in range(3):
        if trial == 1:
            order.reverse()
        if trial == 2:
            order = order[1:] + order[:1]
        graphs = {k: capture(k) for k in order if k not in failed}
        tests = {}
        refs = {}
        for k in dict.fromkeys(aliases.values()):
            try:
                tests[k], refs[k] = verify(graphs[k], case, targets)
            except AssertionError as exc:
                return {
                    "label": label,
                    "seed": seed,
                    "controls": aliases,
                    "failure": k + ": " + str(exc)[:340],
                }
        for k, (suite, _, _) in names.items():
            if k in failed:
                continue
            try:
                tests[k], _ = verify(
                    graphs[k], case, targets, against=refs[aliases[suite]]
                )
            except AssertionError as exc:
                failed[k] = str(exc)[:340]
                del graphs[k]
            finally:
                wt.copy_(targets["original"][0])
                ids.copy_(targets["original"][1])
        checks.append(tests)
        timings = measure(
            {k: v[0] for k, v in graphs.items()},
            args.rounds,
            target_us=args.batch,
            copies=len(banks),
            warmup_us=22000,
        )
        for k, samples in timings.items():
            us[k].append(samples)
        del graphs, refs
    comparisons = {
        k: {ctl: judge(us[ctl], us[k]) for ctl in dict.fromkeys(aliases.values())}
        for k in names
        if k not in failed
    }
    passed = [
        k for k, d in comparisons.items() if all(s["confirmed"] for s in d.values())
    ]
    print(
        label,
        "wins",
        passed,
        "failed",
        list(failed),
        "paired %",
        {
            k: round(min(a["saved_pct"] for a in d.values()), 3)
            for k, d in comparisons.items()
        },
        flush=True,
    )
    return {
        "label": label,
        "seed": seed,
        "copies": len(banks),
        "counts": counts,
        "controls": aliases,
        "checks": checks,
        "failures": failed,
        "us": us,
        "comparisons": comparisons,
        "passed": passed,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "wmma", "fused", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--records", type=Path, default=ROOT / "results")
    p.add_argument("--screens", type=Path, nargs="+", required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--batch", type=int, default=9400)
    args = p.parse_args()
    assert digest(args.original) == PLANS["source"]
    inputs, plans, nominations = nominate(
        args.screens, args.wmma, args.fused, args.records
    )
    base = load(args.original)
    modules = {"wmma": load(args.wmma), "fused": load(args.fused)}
    oracle = lesson(MOE, 4)
    meta = {
        "device": device(),
        "original": digest(args.original),
        "oracle": digest(oracle.__file__),
        "drivers": {
            f: digest(ROOT / f)
            for f in (
                "wmma_repeat.py",
                "wmma_table.py",
                "wmma_check.py",
                "wmma_isa.py",
                "cases.py",
                "recheck_tables.py",
                "palettes.py",
            )
        },
        "screens": inputs,
        "mib": args.mib,
        "offset": args.offset,
        "rounds": args.rounds,
        "batch": args.batch,
    }
    done = set()
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = {r["label"] for r in map(json.loads, f)}
    else:
        append(args.out, meta)
    for label in args.cases or sorted(nominations):
        if label not in done:
            result = evaluate(
                label, nominations[label], plans, base, modules, oracle, args
            )
            if "failure" in result:
                print("rejected control", label, result["failure"][:100], flush=True)
            append(args.out, result)


if __name__ == "__main__":
    main()
