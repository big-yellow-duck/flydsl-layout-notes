"""Freeze first-pass candidates before running fresh independent paired trials."""

from collections import defaultdict
import csv, argparse
from rank import rows, root, runs, dump, prior, ink, mm, priority, classify
import json

shapes = list(csv.DictReader((root.parent / "tuning_shapes.csv").open()))
indices = {(int(v["n"]), int(v["k"])): int(v["id"]) for v in shapes}


def dims(key):
    _, m, n, k, s = key.split("/")
    return tuple(map(int, (m, n, k, s)))


def source(key):
    m, n, k, s = dims(key)
    sid = indices[n, k]
    if sid in mm and s == k:
        return "mm"
    return "vllm"


def collect(tags, caller, limit, threshold):
    pool = defaultdict(dict)
    for tag in tags:
        for r in rows([tag]):
            route = r["route"]
            if source(route) != ("mm" if caller == "mm" else "vllm"):
                continue
            if caller == "torch" and r["id"] not in ink:
                continue
            if "specs" in r:
                if caller not in r["specs"]:
                    continue
                a = classify(r, caller)
                if a["passed"] or a["score"] > -0.02:
                    pool[route][json.dumps(a["spec"], sort_keys=True)] = (
                        a["score"] + 0.07,
                        a["spec"],
                    )
                continue
            base = None
            for result in r["results"]:
                spec = result["spec"]
                if isinstance(spec, str):
                    if spec == ("vllm" if caller == "vllm" else "torch"):
                        base = result["us"]
                    continue
                assert base is not None and result["rel_l2"] < 0.003, (route, result)
                gain = 1 - result["us"] / base
                if gain < threshold and route not in prior:
                    continue
                # Prefer longer rotations over cache-resident two-matrix pilots.
                if (
                    r["m"] <= 128
                    and r["count"] * 2 * r["n"] * r["k"] < (80 << 20)
                    and r["count"] < 4
                    and shapes[r["id"]]["kind"] != "head"
                ):
                    gain -= 0.05
                key = json.dumps(spec, sort_keys=True)
                if key not in pool[route] or pool[route][key][0] < gain:
                    pool[route][key] = (gain, spec)
    out = {}
    for route, options in pool.items():
        best = [spec for gain, spec in sorted(options.values(), key=lambda v: -v[0])]
        chosen = best[:limit]
        if caller == "vllm" and route in prior and prior[route] not in chosen:
            chosen.append(prior[route])
        if chosen:
            out[route] = chosen
    return out


def freeze(tags, caller, cutoff):
    out = {}
    for r in rows(tags):
        assert r["specs"][0] == caller
        a = classify(r, caller)
        if a["passed"] or a["score"] >= cutoff:
            out[r["route"]] = [a["spec"]]
    return out


def eager(tags, heads):
    out = {}
    for r in rows(tags):
        if heads != (shapes[r["id"]]["kind"] == "head"):
            continue
        if r["m"] > 128 and heads:
            continue
        a = classify(r, r["specs"][0])
        if a["passed"] or a["score"] >= 0.01:
            out[r["route"]] = a["spec"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("tags", nargs="+")
    p.add_argument(
        "--method", choices=("screen", "freeze", "head", "dense"), default="screen"
    )
    p.add_argument("--caller", choices=("vllm", "torch", "mm"), default="vllm")
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.005)
    a = p.parse_args()
    if a.method == "screen":
        out = collect(a.tags, a.caller, a.limit, a.threshold)
    elif a.method == "freeze":
        out = freeze(a.tags, a.caller, a.threshold)
    else:
        out = eager(a.tags, a.method == "head")
    dump(a.name, out)
