"""Re-test fast graph tiles through LogitsProcessor with both output dtypes.

Publish only after two fresh paired tests per dtype against duplicated stock
and against any currently chosen head. Failed replacements leave it untouched.
"""

import argparse
import csv
import json
from plans import runs, root, dump, rows
from review import data, pair

MS = (*range(1, 65), 128, 256, 512)


def incumbents():
    with (runs / "pre_head" / "results.csv").open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["source"] == "vllm" and r["kind"] == "head"
        ]


def nominate(items):
    current = {r["key"]: r for r in items if r["mode"] == "eager"}
    result = {}
    for r in items:
        if r["mode"] != "graph" or r["status"] != "selected" or r["key"] not in current:
            continue
        old = current[r["key"]]
        if r["spec"] == old["spec"] or int(r["m"]) not in MS:
            continue
        if (
            old["status"] == "selected"
            and float(r["saved_pct"]) < float(old["saved_pct"]) + 1.0
        ):
            continue
        if float(r["saved_pct"]) > 1.0:
            result[r["key"]] = json.loads(r["spec"])
    return result


def held(suffix):
    return {
        "plan": "hlive_heads",
        "mode": "eager",
        "caller": "vllm",
        "runs": [f"hlive_{suffix}_{i}" for i in "ab"],
    }


def candidates():
    refs = {}
    for suffix in ("cast", "raw"):
        group = held(suffix)
        for r in rows(group["runs"]):
            assert r["cast_fp32"] == (suffix == "cast")
        refs[suffix] = {r["key"]: r for r in pair(group)}
    return {
        k: r["spec"]
        for k, r in refs["cast"].items()
        if all(
            refs[t][k]["status"] == "selected"
            and refs[t][k]["changed_argmax_rows"] == 0
            and refs[t][k]["rounds"] >= 24
            for t in refs
        )
    }


def prior_controls(cands):
    return {
        r["key"]: json.loads(r["spec"])
        for r in incumbents()
        if r["mode"] == "eager" and r["key"] in cands and r["status"] == "selected"
    }


def compare():
    c = candidates()
    prior = prior_controls(c)
    dump("hlive_prior", prior)
    dump("hlive_next", {k: json.loads(c[k]) for k in prior})


def approved(current):
    assert data("hlive_heads") == nominate(incumbents())
    c = candidates()
    prior = data("hlive_prior")
    assert prior == prior_controls(c)
    assert data("hlive_next") == {k: json.loads(c[k]) for k in prior}
    assert all(
        current[k]["status"] == "selected" and json.loads(current[k]["spec"]) == s
        for k, s in prior.items()
    )
    verified = set(c)
    seeds = set()
    if prior:
        for tag in ("cast", "raw"):
            for j in "ab":
                block = list(rows([f"hcmp_{tag}_{j}"]))
                assert (
                    len(block) == len(prior)
                    and {r["key"] for r in block} == prior.keys()
                )
                assert len({r["seed"] for r in block}) == 1
                seeds.add(block[0]["seed"])
                for r in block:
                    k = r["key"]
                    assert r["incumbent"] == prior[k] and r["spec"] == json.loads(c[k])
                    assert (
                        r["cast_fp32"] == (tag == "cast")
                        and r["rounds"] >= 24
                        and r["eviction"] == "read"
                    )
                    if (
                        not r["candidate"]
                        or r["changed_argmax_rows"]
                        or any(
                            m["min_saved_pct"] < max(1, 2 * m["drift_pct"])
                            or min(m["wins"]) < 0.75 * r["rounds"]
                            for m in r["summary"].values()
                        )
                    ):
                        verified.discard(k)
        assert len(seeds) == 4
    print(
        "New eager heads", len(verified), "replaced", len(verified.intersection(prior))
    )
    return {k: c[k] for k in verified}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=("plan", "compare", "bench", "merge"))
    ap.add_argument("--tag")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--no-cast", action="store_true")
    opt = ap.parse_args()
    if opt.job == "plan":
        dump("hlive_heads", nominate(incumbents()))
    elif opt.job == "compare":
        compare()
    elif opt.job == "bench":
        from head_compare import benchmark

        benchmark(
            opt.tag,
            opt.seed,
            opt.reverse,
            prior_name="hlive_prior",
            next_name="hlive_next",
            ms=MS,
            no_cast=opt.no_cast,
        )
    else:
        baseline = json.loads((root / "final.json").read_bytes())
        if data("hlive_heads"):
            baseline["groups"].append(dict(held("cast"), refresh=True))
        (root / "refreshed.json").write_text(json.dumps(baseline, indent=2) + "\n")
