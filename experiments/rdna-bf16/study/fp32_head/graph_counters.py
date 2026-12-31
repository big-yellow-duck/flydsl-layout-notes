"""Match five separate graph replays per arm to trace and wave counters."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import io
import json
import math
from statistics import median
from lab1151.summarize_pmc import profile_samples
from .graph_plan import ROOT, ARCHES, fingerprint
from .graph_selection import read


def decode(tag):
    scope, i, arm, r = tag.split("_")
    assert scope == "inkgraph" and arm in ("stock", "plain", "cap")
    return (int(i), arm), int(r)


def geometry(m, n, cfg):
    if cfg["kernel"].endswith("_wmma"):
        w = 32 * cfg["waves_m"] * cfg["waves_n"]
        return (
            "_projection",
            w,
            w * math.ceil(m / cfg["group_tile_m"]) * math.ceil(n / cfg["group_tile_n"]),
        )
    w = 32 * cfg["waves"]
    if cfg["kernel"].endswith("_packed"):
        return "_packed", w, (n // cfg["cols"]) * w
    assert cfg["kernel"].endswith("_dot")
    return "_bf16_dot", w, n * cfg["lanes"] // cfg["cols"]


def review(arch, idx, *, root=ROOT, stage=ROOT, prefix="ink_pmc"):
    dir = root / ("lab" + arch[3:]) / "runs" / "captured_heads"
    tag = prefix + str(idx)
    pf = dir / "plan.json"
    plan = json.loads(pf.read_bytes())
    trials, _ = read(
        dir / (tag + ".jsonl"), arch, plan, fingerprint(pf, stage), idx, profile=True
    )
    groups, bad, samples = profile_samples((dir / tag).resolve(), decode, complete=True)
    assert groups and not bad, (dir / tag, len(bad), list(bad)[:3])
    assert len(samples) == 3 * len(plan)
    summary = []
    for key, row in sorted(trials.items()):
        m, n, k, p = map(int, key.split("/")[1:])
        for arm in ("stock", "plain", "cap"):
            parts = samples[row["idx"], arm]
            assert set(parts) == set(range(5))
            signatures = {
                tuple(
                    sorted(
                        (r["symbol"], r["Grid_Size"], r["Workgroup_Size"])
                        for r in events
                    )
                )
                for events in parts.values()
            }
            assert len(signatures) == 1, (key, arm, signatures)
            for events in parts.values():
                hits = [
                    r
                    for r in events
                    if r["symbol"].startswith(("_projection", "_packed", "_bf16_dot"))
                ]
                if arm == "stock":
                    assert not hits and len(events) >= 4
                else:
                    assert len(events) == (1 if arm == "cap" else 4), (key, arm, events)
                    assert len(hits) == 1, (key, arm, events)
                    symbol, w, g = geometry(m, n, plan[key][arm])
                    assert hits[0]["symbol"].startswith(symbol)
                    assert (hits[0]["Workgroup_Size"], hits[0]["Grid_Size"]) == (
                        w,
                        g,
                    ), (key, hits[0])
            sample = parts[0]
            out = dict(
                arch=arch,
                gpu=idx,
                key=key,
                method=arm,
                replays=5,
                dispatches=len(sample),
                symbols=" | ".join(r["symbol"] for r in sample),
                max_vgpr=max(r["VGPR_Count"] for r in sample),
                scratch=max(r["Scratch_Size"] for r in sample),
                lds=max(r["LDS_Block_Size"] for r in sample),
            )
            for counter in [
                "SQ_WAVES_sum",
                "SQ_BUSY_CYCLES",
                "SQ_INSTS_ALL_sum",
                "FETCH_SIZE",
            ]:
                if counter in sample[0]:
                    out[counter] = median(
                        sum(r[counter] for r in events) for events in parts.values()
                    )
            assert out["SQ_WAVES_sum"] > 0
            summary.append(out)
    return len(groups), summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("--stage", type=Path, default=ROOT)
    p.add_argument("--card", type=int, choices=[0, 1], required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    count, rows = review(a.arch, a.card, stage=a.stage)
    print(
        a.arch,
        a.card,
        count,
        "dispatches",
        len(rows),
        "measurements",
        Counter((r["method"], r["dispatches"]) for r in rows),
    )
    folder = ROOT / ("lab" + a.arch[3:]) / "runs" / "captured_heads"
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    path = folder / f"counters{a.card}.csv"
    if a.verify:
        assert path.read_bytes() == out.getvalue().encode()
    else:
        path.write_bytes(out.getvalue().encode())
