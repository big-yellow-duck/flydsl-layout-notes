"""Build validation plans and assess paired graph comparisons.

A quick screen nominates candidates only. Every published configuration needs a
fresh, independent measurement against its actual caller on a different seed.
"""

from collections import defaultdict
from statistics import median as med
import json, sys, csv, argparse
from plans import rows, dump, runs, root

prior = json.loads((root / "prior.json").read_text())
ink = {
    *range(161, 175),
    127,
    128,
    142,
    143,
    113,
    129,
    130,
    145,
    *range(121, 127),
    *range(136, 142),
}
mm = {32, 33, 54, 70, 131, 147}
priority = {
    109,
    4,
    24,
    110,
    155,
    115,
    112,
    117,
    111,
    120,
    116,
    154,
    119,
    118,
    114,
    5,
    126,
    128,
    125,
    122,
    129,
    141,
    143,
    140,
    137,
    145,
    32,
    131,
    147,
    150,
    149,
    157,
    133,
    0,
    1,
    2,
    6,
    8,
}


def shortlist(tags, limit=2, all_best=False):
    ranks = defaultdict(list)
    for r in rows(tags):
        key = r["route"]
        for result in r["results"]:
            spec = result["spec"]
            if spec == "vllm":
                base = result["us"]
                continue
            if spec == "torch":
                torch_us = result["us"]
                continue
            reference = max(base, torch_us) if r["id"] in ink | mm else base
            gain = 1 - result["us"] / reference
            if gain >= 0.005 or all_best or r["id"] in priority or key in prior:
                ranks[key].append((gain, spec))
    out = {}
    for key, items in ranks.items():
        pool = []
        for gain, spec in sorted(items, key=lambda x: x[0], reverse=True):
            if spec not in pool:
                pool.append(spec)
            if len(pool) >= limit:
                break
        if key in prior and prior[key] not in pool:
            pool.append(prior[key])
        if pool:
            out[key] = pool
    return out


def compare(r, i, j, mode):
    samples = r[mode]
    b = samples[j]
    a = samples[i]
    assert len(a) == len(b) == r["rounds"] and min(a + b) > 0
    pair = [1 - y / x for x, y in zip(b, a)]
    gains = [1 - med(a) / med(b), med(pair)]
    orders = r["order"]
    for first in (True, False):
        group = [
            t
            for t, o in zip(pair, orders)
            if (o.index(i) < o.index(j % len(samples))) == first
        ]
        assert len(group) >= len(a) // 2
        gains.append(med(group))
    return dict(
        reference_us=med(b),
        candidate_us=med(a),
        saved=gains[0],
        paired=gains[1],
        order1=gains[2],
        order2=gains[3],
        wins=sum(x > 0 for x in pair),
        rounds=len(pair),
    )


def assess(r, i, caller="vllm", strict=True, check_prior=True, reuse=False):
    spec = r["specs"][i]
    assert isinstance(spec, dict)
    j = r["specs"].index(caller)
    reference = [j]
    if r["duplicate"] and j == 0:
        reference.append(-1)
    old = prior.get(r["route"]) if caller == "vllm" else None
    if check_prior and old and spec != old:
        reference.append(r["specs"].index(old))
    margins = []
    passes = []
    data = {}
    for mode in ["warm"] if reuse else ["stream", "warm"]:
        samples = r[mode]
        if not samples[0]:
            raise ValueError("Missing replay result")
        ctrl = med(samples[j])
        drift = abs(1 - med(samples[-1]) / ctrl) if -1 in reference else 0
        for ref in reference:
            stats = compare(r, i, ref, mode)
            if ref == j:
                data[mode] = {**stats, "drift": drift}
            floor = 0.01 if ref not in [j, -1] else max(0.02, 2 * drift)
            gain = min(stats["paired"], stats["saved"])
            passes.append(
                gain >= floor
                and stats["wins"] >= 0.75 * stats["rounds"]
                and min(stats["order1"], stats["order2"]) > 0
            )
            margins.append(gain)
    data["passed"] = all(passes)
    data["score"] = min(margins)
    return data


def classify(r, caller="vllm", check_prior=True, reuse=False):
    results = []
    for i, spec in enumerate(r["specs"]):
        if isinstance(spec, dict):
            a = assess(r, i, caller, check_prior=check_prior, reuse=reuse)
            results.append(dict(spec=spec, **a))
    # Among passing schedules, optimize streaming latency for inference.
    selected = "warm" if reuse else "stream"
    return max(results, key=lambda item: (item["passed"], item[selected]["saved"]))


def freeze(tags, relax=0.0, caller="vllm", check_prior=True):
    out = {}
    for r in rows(tags):
        if caller not in r["specs"]:
            continue
        a = classify(r, caller, check_prior=check_prior)
        if a["passed"] or a["score"] >= 0.02 - relax:
            out[r["route"]] = [a["spec"]]
    return out


def report(tags):
    count = defaultdict(int)
    for r in rows(tags):
        a = classify(r, r["specs"][0])
        count["trials"] += 1
        count["passed"] += int(a["passed"])
        if r["id"] in (4, 109, 110, 24, 126, 112, 115, 155, 128):
            print(
                r["id"],
                r["route"],
                "+" if a["passed"] else "-",
                a["spec"]["kernel"],
                *[
                    round(x, 2)
                    for x in (
                        a["stream"]["reference_us"],
                        a["stream"]["candidate_us"],
                        100 * a["stream"]["saved"],
                        100 * a["warm"]["saved"],
                        100 * a["score"],
                    )
                ],
            )
    print(dict(count))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["report", "shortlist", "freeze"])
    p.add_argument("tags", nargs="+")
    p.add_argument("-o", "--out")
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--all", action="store_true")
    p.add_argument("--relax", type=float, default=0.0)
    args = p.parse_args()
    if args.action == "report":
        report(args.tags)
    elif args.action == "shortlist":
        dump(args.out, shortlist(args.tags, args.limit, args.all))
    else:
        dump(args.out, freeze(args.tags, args.relax))
