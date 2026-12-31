"""Audit vLLM replay measurements and compare stock, comparator and worker.

The unit of replication is a request (or a multi-request decode batch).
Each sample is the mean FULL replay duration or the sum of the captured
PIECEWISE segments for one forward pass. Pool neither graph types nor sizes.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

LAB = Path(__file__).resolve().parent
BASE = LAB / "runs/dec31"
OLD = BASE / "controls/rdna-bf16/lab1151/rdna_linear/routes.json"
ARMS = ("stock", "repeat", "independent", "worker")
CHECKS = ("stock", "independent", "worker")
SUFFIX = ".release.json"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def validate_capture(meta, *, trial=False):
    options = meta["options"]
    package = Path(meta["package"])
    assert (
        meta["arch"] == "gfx1151"
        and meta["kv"] == "bfloat16"
        and meta["dtype"] == "torch.bfloat16"
    )
    assert meta["graph_mode"] == "FULL_AND_PIECEWISE" and meta["before"] == sha(OLD)
    files = package / "SHA256SUMS"
    if not trial or "manifest" in meta:
        assert sha(files) == meta["manifest"]
    elif package == BASE / "pilot":
        files = package / "BASELINE.SHA256SUMS"
        assert sha(files) == sha(BASE / "controls/rdna-bf16/SHA256SUMS")
    for line in files.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = package / name
        assert path.is_relative_to(package) and sha(path) == digest, name
    linear = package / "lab1151/rdna_linear"
    assert meta["routes"] == {p.name: sha(p) for p in linear.glob("*routes.json")}
    for name, h in meta["sources"].items():
        paths = [
            LAB / name,
            BASE / "original" / name,
            package / "integration" / name,
            linear / name,
            BASE / "sources" / h / name,
        ]
        assert any(p.is_file() and sha(p) == h for p in paths), name
    states = meta["state"]
    for first, copy in (
        ("stock", "repeat"),
        ("worker", "worker2"),
        ("independent", "independent2"),
    ):
        assert states[first] == states[copy]
        for op, data in states[first]["ops"].items():
            assert {tuple(k) for k in data["captured"]} <= {
                tuple(k) for k in data["ready"]
            }
            if first == "stock" or (
                first == "independent"
                and options["comparator"] == "release"
                and op != "vllm"
            ):
                assert not data["captured"] and not data["plans"]
        if options["mode"] == "full":
            assert all(
                states[first]["qsa"][str(w)] == 10 for w in meta["rows"].values()
            )
    full = options["mode"] == "full"
    sizes = options["batches" if full else "rows"]
    assert set(sizes) == set(map(int, meta["rows"]))
    for size in sizes:
        width = meta["rows"][str(size)]
        assert size <= width
        if "capture_sizes" in meta:
            assert width in meta["capture_sizes"]
    return full, sizes


def validate(meta, *, trial=False):
    full, sizes = validate_capture(meta, trial=trial)
    options = meta["options"]
    seen = {}
    for r in meta["checks"]:
        key = r["size"], r["arm"]
        assert key not in seen
        seen[key] = r
        assert r["total"] == 248320 * (r["size"] * options["steps"] if full else 1)
        if not trial or "replays" in r:
            assert r["replays"] == [r["digest"]] * 3
        assert len(r["digest"]) == 64
        if r["arm"] == "stock":
            assert r["digest"] == r["stock"] and not (r["changed"] or r["choices"])
    assert set(seen) == set(itertools.product(sizes, CHECKS))
    assert all(r["stock"] == seen[m, "stock"]["digest"] for (m, _), r in seen.items())
    return seen


def load(tag, trial=False):
    file = BASE / (tag + SUFFIX)
    meta = json.loads(file.read_bytes())
    repeats = validate(meta, trial=trial)
    opt = meta["options"]
    assert opt["tag"] == "dec31/" + tag and not (opt["profile"] or opt["quality_only"])
    if not trial:
        assert opt["rounds"] == 24
    full = opt["mode"] == "full"
    sizes = opt["batches" if full else "rows"]
    by_size = defaultdict(lambda: defaultdict(dict))
    diag = {}
    for line in (BASE / (tag + ".jsonl")).read_text().splitlines():
        r = json.loads(line)
        d = r.get("check", r)
        m, arm = d["batch" if full else "prompt"], d["arm"]
        assert arm in ARMS and m in sizes
        assert meta["rows"][str(m)] == d["capture_rows" if full else "width"]
        if "check" in r:
            assert (m, arm) not in diag
            diag[m, arm] = d
            check = repeats[m, arm if arm != "repeat" else "stock"]
            assert d["changed"] == check["changed"]
            if full:
                assert (
                    d["choices"] == check["choices"] and d["logits"] == check["total"]
                )
                assert (
                    d["steps"] == opt["steps"]
                    and d["prompt"] == opt["prefix_rows"] // m
                )
            else:
                assert int(d["token"] != diag[m, "stock"]["token"]) == check["choices"]
            continue
        assert r["history"] == diag[m, arm]["history"] == diag[m, "stock"]["history"]
        assert (r["seed"], r["reverse"]) == (opt["seed"], opt["reverse"])
        assert (
            r["clock"]
            == meta["clock"]
            == ("hip_event_per_replay" if full else "hip_event_per_segment")
        )
        times = r["graph_ms"]
        assert all(t > 0 and math.isfinite(t) for t in times)
        if full:
            assert r["warm"] == opt["warm"] and r["steps"] == opt["steps"]
            assert len(times) == r["steps"] - r["warm"]
        else:
            width = str(r["width"])
            assert [len(times), r["eager_breaks"]] == meta["audit"]["layouts"][width]
            assert r["token"] == diag[m, arm]["token"]
        group = by_size[m][r["round"]]
        assert arm not in group
        group[arm] = (r["slot"], st.mean(times) if full else sum(times))
    assert set(diag) == set(itertools.product(sizes, ARMS)) and set(by_size) == set(
        sizes
    )
    rng = random.Random(opt["seed"])
    for m in sizes[::-1] if opt["reverse"] else sizes:
        orders = list(itertools.permutations(ARMS))
        rng.shuffle(orders)
        groups = by_size[m]
        assert set(groups) == set(range(opt["rounds"]))
        for i, r in groups.items():
            assert set(r) == set(ARMS)
            assert all(r[arm][0] == j for j, arm in enumerate(orders[i]))
    return meta, repeats, diag, by_size


def estimate(rounds, arm, base):
    a = [r[arm][1] for r in rounds]
    b = [r[base][1] for r in rounds]
    gain = [100 * (1 - t / ref) for t, ref in zip(a, b, strict=True)]
    orders = [r[arm][0] < r[base][0] for r in rounds]
    by_order = [
        st.median(v for v, side in zip(gain, orders, strict=True) if side == o)
        for o in set(orders)
    ]
    return (
        min(st.median(gain), 100 * (1 - st.median(a) / st.median(b))),
        sum(x > 0 for x in gain),
        min(by_order),
    )


def summarize(tags, *, trial=False):
    sessions = [load(t, trial) for t in tags]
    header = sessions[0][0]
    options = header["options"]
    full = options["mode"] == "full"
    if not trial:
        assert len(tags) == 2 and {s[0]["options"]["reverse"] for s in sessions} == {
            False,
            True,
        }
    assert len({s[0]["options"]["seed"] for s in sessions}) == len(tags)
    for meta, _, _, _ in sessions:
        for key in (
            "routes",
            "kv",
            "dtype",
            "model",
            "clock",
            "sources",
            "breakable",
            "manifest",
            "rows",
        ):
            assert meta.get(key) == header.get(key)
        assert all(
            meta["options"][k] == v
            for k, v in options.items()
            if k not in ("tag", "seed", "reverse")
        )
    output = []
    for m in sorted(sessions[0][3]):
        groups = [list(s[3][m].values()) for s in sessions]
        times = {
            arm: st.mean(st.median(row[arm][1] for row in group) for group in groups)
            for arm in ARMS
        }
        stock = st.mean((times["stock"], times["repeat"]))
        drift = [
            abs(
                1
                - st.median(r["stock"][1] for r in group)
                / st.median(r["repeat"][1] for r in group)
            )
            * 100
            for group in groups
        ]
        result = {
            "mode": options["mode"],
            "rows": m,
            "capture_width": header["rows"][str(m)],
            "rounds_per_arm": sum(map(len, groups)),
            "stock_ms": stock,
            "repeat_drift_pct": max(drift),
            "comparator": options["comparator"],
            "before_ms": times["independent"],
            "worker_ms": times["worker"],
            "vs_stock_pct": 100 * (1 - times["worker"] / stock),
            "vs_before_pct": 100 * (1 - times["worker"] / times["independent"]),
        }
        for name, controls in (
            ("stock", ("stock", "repeat")),
            ("before", ("independent",)),
        ):
            checks = [
                estimate(group, "worker", c) for group in groups for c in controls
            ]
            gain, wins, order = map(min, zip(*checks))
            result.update(
                {
                    name + "_min_gain_pct": gain,
                    name + "_min_wins": wins,
                    name + "_weaker_order_pct": order,
                    name + "_passes": not trial
                    and gain >= max(1, 2 * max(drift))
                    and order > 0
                    and wins >= 18,
                }
            )
        for arm in ("independent", "worker"):
            info = [s[1][m, arm] for s in sessions]
            hist = {s[2][m, arm]["history"] for s in sessions}
            assert len(hist) == 1
            result.update(
                {
                    arm + "_changed": max(r["changed"] for r in info),
                    arm + "_choices": max(r["choices"] for r in info),
                    arm + "_cross_run_identical": len({r["digest"] for r in info}) == 1
                    if len(info) > 1
                    else None,
                    arm + "_rel_l2": max(
                        s[2][m, arm]["max_rel_l2" if full else "rel_l2"]
                        for s in sessions
                    ),
                }
            )
        result["choices_checked"] = (options["steps"] - 1) * m if full else 1
        result["stock_cross_run_identical"] = (
            len({s[1][m, "stock"]["digest"] for s in sessions}) == 1
            if len(tags) > 1
            else None
        )
        print(
            options["mode"],
            m,
            "ms",
            *(round(s, 4) for s in (stock, times["independent"], times["worker"])),
            "gain %",
            round(result["vs_stock_pct"], 2),
            round(result["vs_before_pct"], 2),
            "choices",
            result["independent_choices"],
            result["worker_choices"],
            "passes",
            result["stock_passes"],
            result["before_passes"],
        )
        output.append(result)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--trial", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    rows = summarize(a.tags, trial=a.trial)
    if a.output:
        with a.output.open("x") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
