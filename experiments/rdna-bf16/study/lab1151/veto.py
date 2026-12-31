"""Apply additional Qwen4 rotation checks without changing the nominated kernel."""

import argparse, csv, json
from collections import Counter
from pathlib import Path
from review import publish, write_csv
from recheck_heads import verify, incorporate
from plans import root, runs, rows
from real_roles import roles


def apply(original, after, tags, dest, save, heads):
    baseline = json.loads(original.read_text())
    veto = set(map(tuple, baseline.get("exclude", [])))
    raw = publish(original, dest / "before", False)
    chosen = {
        (r["source"], r["mode"], r["key"]): r for r in raw if r["status"] == "selected"
    }
    measurements = {}
    for tag in tags:
        for r in rows([tag]):
            sig = "vllm", r["mode"], r["key"]
            if sig not in chosen or json.loads(chosen[sig]["spec"]) != r["spec"]:
                # A new set of candidates can replace an entire route.
                continue
            assert r["rel_l2_stock"] < 0.006 and r["rel_l2_fp32"] < 0.003
            assert r["layers"] == roles[r["id"]][3]
            assert r["rounds"] >= 12 and all(len(x) == r["rounds"] for x in r["times"])
            if sig in measurements:
                prev = measurements[sig]
                assert prev["seed"] != r["seed"]
                assert prev["passed"] or not r["passed"], (
                    "Cannot rescue a previously vetoed route"
                )
            measurements[sig] = dict(
                tag=tag,
                **{k: v for k, v in r.items() if k not in ("order", "times", "spec")},
            )
            if not r["passed"]:
                veto.add(sig)
    required = {
        sig
        for sig, r in chosen.items()
        if r["source"] == "vllm"
        and r["id"] in roles
        and (r["n"], r["k"], r["stride"]) == roles[r["id"]][:3]
    }
    assert required == measurements.keys(), required ^ measurements.keys()
    print("Real weight rotations", Counter(v["passed"] for v in measurements.values()))
    write_csv(dest / "rotation.csv", list(measurements.values()))
    checks = verify(heads, chosen, dest, veto)
    baseline["exclude"] = sorted(veto)
    after.write_text(json.dumps(baseline, indent=2) + "\n")
    final = publish(after, dest, save)
    for r in final:
        sig = (r["source"], r["mode"], r["key"])
        incorporate(r, checks)
        if sig in measurements:
            r.update(
                {
                    "rotation_" + k: v
                    for k, v in measurements[sig].items()
                    if k not in ("id", "key", "mode", "m")
                }
            )
    write_csv(dest / "results.csv", final)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("tags", nargs="+")
    p.add_argument("--dest", type=Path, default=runs / "reviewed")
    p.add_argument("--save", action="store_true")
    p.add_argument("--heads", nargs="+", default=[])
    args = p.parse_args()
    apply(args.before, args.after, args.tags, args.dest, args.save, args.heads)
