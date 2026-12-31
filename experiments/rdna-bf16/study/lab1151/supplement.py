"""Recover winning schedules from longer rotations and underfilled tile sweeps.

Each entry is compared within its own experiment, so a noisy control or
shorter rotation cannot displace the best candidate from another experiment.
"""

import json, sys
from rank import rows, runs, dump, prior, ink, mm
from prepare import source
from collections import defaultdict


def extend(tags, known, caller):
    already = defaultdict(list)
    for tag in known:
        for r in rows([tag]):
            if r["specs"][0] == caller:
                already[r["route"]].extend(r["specs"])
    plans = defaultdict(list)
    for tag in tags:
        for r in rows([tag]):
            if caller == "torch" and r["id"] not in ink:
                continue
            if caller == "mm" and source(r["route"]) != "mm":
                continue
            if caller == "vllm" and source(r["route"]) != "vllm":
                continue
            key = r["route"]
            if key not in already:
                continue
            base = r["results"][0 if caller == "vllm" else 1]["us"]
            options = [v for v in r["results"] if isinstance(v["spec"], dict)]
            options.sort(key=lambda q: q["us"])
            for v in options[: (3 if tag in ("packs", "skinny_b") else 2)]:
                c = v["spec"]
                if c in already[key] or c in plans.get(key, []):
                    continue
                if v["us"] > base * 1.03:
                    continue
                plans[key].append(c)
    return dict(plans)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--tags", type=str, nargs="+", required=True)
    p.add_argument("--known", type=str, nargs="+", required=True)
    p.add_argument("--caller", default="vllm", choices=["vllm", "torch", "mm"])
    args = p.parse_args()
    dump(args.name, extend(args.tags, args.known, args.caller))
