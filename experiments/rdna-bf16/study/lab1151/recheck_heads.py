"""Check frozen BF16-output heads with and without a downstream FP32 cast."""

import argparse, json
from pathlib import Path
from plans import root, runs, dump, rows
from review import pair, write_csv


def make(tag, evidence, exclude):
    with evidence.open() as f:
        import csv

        entries = list(csv.DictReader(f))
    old = {}
    for plan in exclude:
        old.update(json.loads((runs / (plan + "_heads.json")).read_text()))
    selected = {
        r["key"]: json.loads(r["spec"])
        for r in entries
        if r["source"] == "vllm"
        and r["mode"] == "eager"
        and r["kind"] == "head"
        and r["status"] == "selected"
    }
    plan = {k: v for k, v in selected.items() if old.get(k) != v}
    dump(tag + "_heads", plan)


def verify(tags, chosen, dest, veto):
    checks = {}
    for tag in tags:
        for suffix, cast in (("_cast", True), ("_raw", False)):
            names = [tag + suffix + token for token in ("_a", "_b")]
            meta = dict(plan=tag + "_heads", mode="eager", runs=names)
            for item in rows(names):
                assert item["cast_fp32"] == cast and item["eviction"] == "read"
            for r in pair(meta):
                sig = "vllm", "eager", r["key"]
                if sig not in chosen or chosen[sig]["spec"] != r["spec"]:
                    continue
                checks.setdefault(sig, {})[cast] = r
                if r["status"] != "selected":
                    veto.add(sig)
    if tags:
        expected = {
            sig
            for sig, r in chosen.items()
            if sig[:2] == ("vllm", "eager") and r["kind"] == "head"
        }
        assert expected == set(checks), expected ^ set(checks)
        assert all(len(x) == 2 for x in checks.values())
        write_csv(
            dest / "heads.csv",
            [
                dict(cast_fp32=cast, **r)
                for pair_data in checks.values()
                for cast, r in pair_data.items()
            ],
        )
        print("cast and raw", len(checks), "accepted", len(set(checks) - veto))
    return checks


def incorporate(row, checks):
    sig = row["source"], row["mode"], row["key"]
    if sig not in checks:
        return
    modes = checks[sig]
    row["nomination"] = row["run1"] + "+" + row["run2"]
    for flag, prefix in ((True, ""), (False, "raw_")):
        for k, v in modes[flag].items():
            if k in (
                "status",
                "dispatch_us",
                "mode",
                "kind",
                "source",
                "key",
                "kernel",
                "spec",
                "id",
                "arch",
                "n",
                "m",
                "stride",
                "k",
            ):
                continue
            row[prefix + k] = v
    row["dispatch_us"] = (
        row["candidate_us"] if row["status"] == "selected" else row["control_us"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("evidence", type=Path)
    p.add_argument("--minus", nargs="+", default=[])
    a = p.parse_args()
    make(a.tag, a.evidence, a.minus)
