"""Test specialization of the top dynamic WMMA tiles on real pitches."""

from plans import rows, dump
from collections import defaultdict


def plan(tags, ids, ms):
    choices = defaultdict(list)
    for r in rows(tags):
        if r["id"] not in ids or r["m"] not in ms:
            continue
        if r["n"] * r["k"] * r["m"] > 400e9:
            continue
        valid = [
            v
            for v in r["results"]
            if isinstance(v["spec"], dict)
            and v["spec"]["kernel"] in ("stream", "prefetch")
        ]
        if not valid:
            continue
        best = min(valid, key=lambda x: x["us"])
        choices[r["route"]].append((best["us"], best["spec"]))
    out = {}
    for key, options in choices.items():
        fastest = min(options, key=lambda x: x[0])[1]
        out[key] = [
            fastest,
            {**fastest, "kernel": "fixed", "specialize": 1},
            {**fastest, "kernel": "fixed", "specialize": 2},
        ]
    return out


if __name__ == "__main__":
    base = ["p0", "p0large", "direct_pilot", "prefill_pilot", "wide_pilot"]
    ids = [
        109,
        24,
        110,
        112,
        117,
        111,
        115,
        116,
        155,
        120,
        4,
        126,
        125,
        128,
        145,
        141,
        32,
    ]
    ms = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    p = plan(base, ids, ms)
    dump("fixed_search", p)
    pilot = [(8, 12288), (512, 12288), (256, 8600)]
    dump(
        "fixed_sample",
        {k: v for k, v in p.items() if tuple(map(int, k.split("/")[1:3])) in pilot},
    )
