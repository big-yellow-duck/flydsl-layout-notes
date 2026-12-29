"""Build an exact dispatch table and inspect every measured fallback."""

import csv
import statistics as st
from collections import Counter

from choose import measurements, proposals
from stats import passed, rows, stats


def write(p, data):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def export():
    with open("shapes.csv") as source:
        shapes = list(csv.DictReader(source))
    first = measurements()
    picked = proposals()
    baseline = {(r["id"], r["m"]): r for r in rows("base")}
    test = {(r["id"], r["m"]): r for r in rows("verify")}
    results = []
    winners = []
    powers = {1 << i for i in range(14)}
    full = powers | {5, 6, 7}
    assert set(first) == {(i, m) for i in range(len(shapes)) for m in full}
    assert set(baseline) == {(i, m) for i in range(len(shapes)) for m in powers}
    assert set(picked) == set(test)
    for tag in ("base", "screen", "verify"):
        data = rows(tag)
        assert len(data) == len({(r["id"], r["m"]) for r in data})
        for r in data:
            shape = shapes[r["id"]]
            assert (r["id"], r["n"], r["k"]) == tuple(
                int(shape[v]) for v in ("id", "n", "k")
            )
            assert all(
                len(t) == (24 if tag == "verify" else 12) for t in r["times"].values()
            )
            assert all(
                value < (0.006 if name.endswith("_vs_vllm") else 0.003)
                for name, value in r["errors"].items()
            )
    for pair, records in sorted(first.items()):
        sid, m = pair
        r = records["current"]
        n, k = r["n"], r["k"]
        # Preserve the power-of-two baseline from the first pass except
        # where the initial slab size broke the block traversal.
        initial = baseline.get(pair, r) if m * n < 2**30 else r
        v, f, delta, wins, _paired = stats(initial)
        hold = test.get(pair)
        passkey = None
        if hold:
            assert (
                r["gpu"] != hold["gpu"]
                and hold["m"] == m
                and hold["n"] == n
                and hold["k"] == k
            )
            for candidate in [picked[pair][0], "current"]:
                if candidate not in hold["config"]:
                    continue
                assert (
                    records[candidate]["config"][candidate] == hold["config"][candidate]
                )
                if not (
                    passed(records[candidate], candidate) and passed(hold, candidate)
                ):
                    continue
                if candidate != "current":
                    old = hold["times"]["current"]
                    new = hold["times"][candidate]
                    if (
                        st.median(new) >= st.median(old)
                        or sum(a < b for a, b in zip(new, old)) <= len(old) / 2
                    ):
                        continue
                passkey = candidate
                break
        if passkey:
            winners.append(dict(m=m, n=n, k=k, **hold["config"][passkey]))
        b = stats(hold, passkey or picked[pair][0]) if hold else None
        values = {
            "id": sid,
            "kind": shapes[sid]["kind"],
            "m": m,
            "n": n,
            "k": k,
            "gpu": initial["gpu"],
            "vllm_us": round(v, 4),
            "current_us": round(f, 4),
            "current_saved_pct": round(delta, 3),
            "current_wins": wins,
            "route": passkey or "vllm",
            "candidate": picked[pair][0] if hold else "",
            "validated_config": (passkey or picked[pair][0]) if hold else "",
            "validation_gpu": hold["gpu"] if hold else "",
            "validation_vllm_us": round(b[0], 4) if b else "",
            "validation_flydsl_us": round(b[1], 4) if b else "",
            "validation_wins": b[3] if b else "",
            "selected_saved_pct": round(b[2], 3) if passkey else 0,
            "current_rel_l2": initial["errors"]["current"],
            "source": shapes[sid]["source"],
        }
        results.append(values)
    write("winners.csv", winners)
    write("baseline.csv", results)
    summary = []
    for kind in ("head", "dense", "all"):
        for m in [*sorted(full), "powers", "5-7", "all"]:
            rs = [
                r
                for r in results
                if (
                    m == "all"
                    or r["m"] == m
                    or (m == "powers" and r["m"] in powers)
                    or (m == "5-7" and r["m"] in (5, 6, 7))
                )
                and kind in ("all", r["kind"])
            ]
            won = [r for r in rs if r["route"] != "vllm"]

            def mid(key, group):
                return round(st.median(r[key] for r in group), 3) if group else ""

            summary.append(
                {
                    "kind": kind,
                    "m": m,
                    "baseline_faster": sum(r["current_saved_pct"] > 0 for r in rs),
                    "cases": len(rs),
                    "current_wins": sum(r["route"] == "current" for r in rs),
                    "other_wins": sum(r["route"] == "other" for r in rs),
                    "vllm_fallback": len(rs) - len(won),
                    "median_vllm_us": mid("vllm_us", rs),
                    "median_current_us": mid("current_us", rs),
                    "median_current_saved_pct": mid("current_saved_pct", rs),
                    "median_gain_on_selected_pct": mid("selected_saved_pct", won),
                    "estimated_grid_saved_pct": round(
                        100
                        * (
                            1
                            - st.geometric_mean(
                                1 - r["selected_saved_pct"] / 100 for r in rs
                            )
                        ),
                        3,
                    ),
                }
            )
    write("summary.csv", summary)
    print("screened", len(first), "retested", len(picked), "accepted", len(winners))
    print("routes", Counter(r["route"] for r in results))
    print("configs", len({tuple(list(r.values())[3:]) for r in winners}))
    print(
        "max_error",
        max(
            max(r["errors"].values())
            for tag in ("base", "screen", "verify")
            for r in rows(tag)
        ),
    )


if __name__ == "__main__":
    export()
