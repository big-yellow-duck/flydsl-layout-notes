"""Validate and replay the Inkling FP32 head graph decision on each card."""

import argparse
import csv
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, median

from .graph_plan import ROOT, ARCHES, keys, fingerprint


def read(file, arch, plan, sha, which, *, profile=False, partial=False):
    info = set()
    pairs = {}
    for r in map(json.loads, file.read_text().splitlines()):
        k = r["key"]
        assert k not in pairs and r["config"] == plan[k] and r["arch"] == arch
        assert r["idx"] == sorted(plan).index(k)
        assert r["source_sha"] == sha and r["clock"] == "hip_event_per_replay"
        assert r["profile"] == profile and r["reverse"] == bool(which)
        assert r["gpu"] == (0 if arch == "gfx1151" else which)
        assert len(r["errors"]) == 4 and r["errors"][:2] == [r["errors"][0]] * 2
        assert r["errors"][0][0] == r["errors"][0][2] == 0
        for a, b, c in r["errors"]:
            assert (
                0 <= max(a, b) < 2.0e-5
                and min(a, b) >= 0
                and 0 <= c <= int(k.split("/")[1])
            )
        assert 0 <= r["epilogue_abs"] < 1e-4 and math.isfinite(r["epilogue_rel"])
        if not profile:
            assert Counter(tuple(o) for o in r["order"]) == Counter(
                permutations(range(4))
            )
            for block in ("read", "warm"):
                assert len(r[block]) == 4
                for v in r[block]:
                    assert len(v) == 24 and all(t > 0 and math.isfinite(t) for t in v)
        info.add((r["device"], r["seed"], r["torch"]))
        pairs[k] = r
    assert (partial or pairs.keys() == plan.keys()) and len(info) == 1
    return pairs, info.pop()


def score(row, mode, idx, refs):
    series = row[mode]
    med = list(map(median, series))
    drift = 100 * abs(med[1] / med[0] - 1)
    gains = []
    wins = []
    ordered = []
    for j in refs:
        ratios = [
            100 * (1 - u / v) for u, v in zip(series[idx], series[j], strict=True)
        ]
        gains.extend([100 * (1 - med[idx] / med[j]), median(ratios)])
        wins.append(sum(t > 0 for t in ratios))
        for first in (True, False):
            halves = [
                v
                for v, o in zip(ratios, row["order"], strict=True)
                if (o.index(idx) < o.index(j)) == first
            ]
            assert len(halves) == 12
            ordered.append(median(halves))
    return dict(
        min_saved_pct=min(gains),
        min_order_pct=min(ordered),
        drift_pct=drift,
        min_wins=min(wins),
        passed=min(gains) >= max(2.0, 2 * drift)
        and min(wins) >= 18
        and min(ordered) > 0,
    )


def review(arch, folder, tag, *, stage=ROOT, partial=False):
    planfile = folder / "plan.json"
    plan = json.loads(planfile.read_bytes())
    ids = keys(arch)
    assert plan.keys() == ids.keys()
    digest = fingerprint(planfile, stage)
    files = [folder / (tag + str(i) + ".jsonl") for i in range(2)]
    (a, sa), (b, sb) = [
        read(f, arch, plan, digest, i, partial=partial) for i, f in enumerate(files)
    ]
    assert sa[1] != sb[1] and sa[2] == sb[2]
    routes = {"logits": {}, "capped": {}}
    results = []
    for k in sorted(a.keys() & b.keys()):
        m, n, inner, pitch = map(int, k.split("/")[1:])
        assert pitch == inner
        controls = (a[k], b[k])
        for src, name, idx in (("logits", "plain", 2), ("capped", "cap", 3)):
            cfg = plan[k][name]
            prior = src == "capped" and k in routes["logits"]
            indices = [0, 1, 2] if prior else [0, 1]
            stats = [
                score(r, mode, idx, indices)
                for r in controls
                for mode in ("read", "warm")
            ]
            errors = [r["errors"][idx] for r in controls]
            epilogue = src == "logits" or all(
                r["epilogue_rel"] < 2e-5 and not r["epilogue_argmax"] for r in controls
            )
            passed = (
                epilogue
                and all(t["passed"] for t in stats)
                and not any(e[2] for e in errors)
            )
            if passed:
                routes[src][k] = cfg
            out = dict(
                arch=arch,
                source=src,
                mode="graph",
                id=ids[k],
                m=m,
                n=n,
                k=inner,
                stride=pitch,
                key=k,
                kernel=cfg["kernel"],
                spec=json.dumps(cfg, sort_keys=True, separators=(",", ":")),
                output_dtype="float32",
                soft_cap=30,
                rounds=24,
                layers=1,
                status="selected" if passed else "stock",
                run1=files[0].name,
                run2=files[1].name,
                clock=a[k]["clock"],
                source_sha=digest,
                rel_l2_stock=max(e[0] for e in errors),
                rel_l2_fp32=max(e[1] for e in errors),
                changed_argmax_rows=sum(e[2] for e in errors),
                epilogue_pass=epilogue,
                min_saved_pct=min(t["min_saved_pct"] for t in stats),
                min_order_pct=min(t["min_order_pct"] for t in stats),
                min_wins=min(t["min_wins"] for t in stats),
                drift_pct=max(t["drift_pct"] for t in stats),
            )
            for mode, prefix in (("read", ""), ("warm", "warm_")):

                def value(i):
                    return mean(median(r[mode][i]) for r in controls)

                base = mean([value(0), value(1)])
                candidate = value(idx)
                out[prefix + "control_us"] = base
                out[prefix + "candidate_us"] = candidate
                out[prefix + "dispatch_us"] = candidate if passed else base
                out[prefix + "saved_pct"] = 100 * (1 - candidate / base)
                if src == "capped":
                    out["prior_kernel"] = (
                        routes["logits"][k]["kernel"] if prior else "stock"
                    )
                    out[prefix + "prior_us"] = value(2) if prior else base
                    out[prefix + "prior_candidate_us"] = candidate
            results.append(out)
    return results, routes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("--stage", type=Path, default=ROOT)
    p.add_argument("--tag", default="ink_ev")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    folder = ROOT / ("lab" + args.arch[3:]) / "runs" / "captured_heads"
    results, routes = review(
        args.arch, folder, args.tag, stage=args.stage, partial=args.partial
    )
    print(
        len(results), Counter((r["source"], r["status"], r["kernel"]) for r in results)
    )
    if args.partial:
        assert not args.verify
        return
    assert len(results) == 112
    import io

    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, list(dict.fromkeys(k for r in results for k in r)))
    w.writeheader()
    w.writerows(results)
    outputs = {
        "results.csv": stream.getvalue(),
        **{
            name + "_routes.json": json.dumps(data, indent=2, sort_keys=True) + "\n"
            for name, data in routes.items()
        },
    }
    for name, content in outputs.items():
        file = folder / name
        if args.verify:
            assert file.read_bytes() == content.encode(), file
        else:
            tmp = file.with_suffix(".tmp")
            tmp.write_bytes(content.encode())
            tmp.replace(file)


if __name__ == "__main__":
    main()
