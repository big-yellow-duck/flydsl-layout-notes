"""Check the GPU 1 fusion preview and its separate retest against the selector."""

import argparse
from pathlib import Path
from statistics import median

from common import RESULTS, SHAPES, digest, paired
from compare import samples
from confirm import consistent, decisions
from outcomes import col, save
from records import materialize
from report import calibration, percentile
from tune import restore, rows

ROOT = Path(__file__).resolve().parent
SIZES = (1024, 2048, 4096, 8192)


def read(path, keys=None):
    it = rows(path)
    header = next(it)
    assert header["device"]["rocr"] == "1" and header["device"]["pci_bus"] == 114
    cases = {}
    for r in it:
        key = r["model"], r["m"] - int("preset" in r and "stability" in r)
        assert key not in cases
        cases[key] = r
    assert set(cases) == (keys or {(name, m) for name in SHAPES for m in SIZES})
    return header, cases


def validate(r, old, rounds=60):
    timings = {restore(run["plan"]): run["us"] for run in r["runs"] if "us" in run}
    assert r["captures"] == 3 and all(
        len(t) == rounds and min(t) > 0 for t in timings.values()
    )
    for name, plan in zip(("specialist", "selector"), old, strict=True):
        selected = restore(r[name])
        verdict = r["changes"][name]
        if selected == plan:
            assert verdict is None
            continue
        before, after = timings[plan], timings[selected]
        assert consistent(before, after)
        group = [paired(before[i::3], after[i::3]) for i in range(3)]
        assert all(x["pass"] for x in group)
        assert verdict == {**paired(before, after), "by_capture": group}
    return median(timings[old[1]]), median(timings[restore(r["selector"])])


def boundary(main, data, observations, sources):
    """Recheck both proposals near the bandwidth to compute transition."""
    keys = {("Qwen4", 1024), ("Qwen3.8", 2048)}
    h, records = read(observations / "border-verified.jsonl", keys)
    assert h["driver"] == digest(sources / "finalfold" / "confirm.py")
    assert h["source"] == digest(sources / "boundary.py")
    assert h["test"] == [digest(data["boundary-check"])]
    assert h["baseline"] == digest(main["rescaled"])
    assert h["rounds"] == 144 and h["captures"] == 3
    assert h["time_us"] == 12000 and h["count"] == 5
    controls = decisions(main["rescaled"])
    rates = calibration(
        [RESULTS / "calibration-first.json", RESULTS / "calibration.json"]
    )
    for key, r in records.items():
        model, m = key
        ref = samples(model, m)
        assert ref["seed"] == r["seed"] and ref["counts"] == r["counts"]
        assert all(
            0 <= v["check"]["relative_l2"] < 0.002 for v in r["runs"] if "us" in v
        )
        old, new = validate(r, controls[key], h["rounds"])
        win = r["changes"]["selector"]
        hidden, width, _, k = SHAPES[model]
        active = sum(c > 0 for c in r["counts"])
        size = active * (3 * hidden * width * 9 // 16 + 8) + 4 * m * hidden + 8 * m * k
        stream = size / (rates["gbps"] * 1e3)
        compute = 6 * m * k * hidden * width / (rates["dense"] * 1e6)
        assert stream > compute
        times = next(v["us"] for v in r["runs"] if v["plan"] == r["selector"])
        yield {
            "model": model,
            "m": m,
            "active": active,
            "stream_us": col(stream),
            "dense_us": col(compute),
            "control_us": col(old),
            "retained_us": col(new),
            "retained_roof_pct": col(100 * stream / new),
            "p90_us": col(percentile(times, 0.9)),
            "target85_us": col(stream / 0.85),
            "rounds_at_85": sum(t <= stream / 0.85 for t in times),
            "accepted": int(bool(win)),
            "saved_pct": col(win["saved_pct"]) if win else "",
            "wins": win["wins"] if win else "",
            "min_capture_pct": col(min(v["saved_pct"] for v in win["by_capture"]))
            if win
            else "",
        }


def check(main, data, observations, sources):
    g, graphs = read(observations / "fold-graphs.jsonl")
    k, skew = read(observations / "fold-skew.jsonl")
    s, split = read(observations / "fold-split.jsonl")
    h, held = read(observations / "fold-held.jsonl")
    preview = sources / "finalfold"
    selector = preview / "08-selector/solution.py"
    assert g["selector"] == k["source"] == s["source"] == digest(selector)
    experimental = rows(observations / "order-proof.jsonl")
    info = next(experimental)
    assert info["selector"] == g["selector"] and info["oracle"] == k["oracle"]
    assert info["driver"] == digest(ROOT / "replay_order.py")
    assert info["repeats"] == 32 and info["device"]["rocr"] == "1"
    for r, live in zip(experimental, (8200, 1025), strict=True):
        assert (
            r["m"] == 1025
            and r["rows"] == live
            and r["seed"] == skew["Qwen4", 1024]["seed"]
        )
        assert r["matched_rows"] == info["repeats"] * live
        assert r["fixed_with_motion"] == r["stable_orders"] == 4
        assert r["variable_order"] == 31 and 0 < r["changed"] <= 31
        assert r["relative_l2"] < 0.002 and r["max_abs"] <= 0.008
    assert k["repeats"] == 24 and s["rounds"] == 24
    assert h["driver"] == digest(preview / "confirm.py")
    assert s["driver"] == digest(preview / "breakdown.py")
    assert h["source"] == digest(sources / "folded.py")
    assert h["test"] == [digest(data["folded-check"])]
    assert h["baseline"] == digest(main["held"])
    assert h["rounds"] == 60 and h["captures"] == 3
    controls = decisions(main["held"])
    for key, a in graphs.items():
        model, m = key
        b, c, r = skew[key], split[key], held[key]
        ref = samples(model, m)
        assert ref["seed"] == r["seed"] == c["seed"] == a["seed"]
        assert r["counts"] == ref["counts"]
        assert b["preset"] == f"{model}-m{m}"
        assert b["checks"]["all_invalid"] is True
        assert (
            set(b["stability"])
            == set(b["checks"])
            == {"one_expert", "one_live_slot", "all_invalid", "skew"}
        )
        assert b["stability"]["all_invalid"]["changed"] == 0
        checks = [a["check"], c["check"], c["stage_check"]]
        checks.extend(v for v in b["checks"].values() if v is not True)
        checks.extend(v["check"] for v in r["runs"] if "us" in v)
        assert all(0 <= v["relative_l2"] < 0.002 for v in checks)
        count = len(a["order"])
        assert a["nodes"] == {"kernel": count} and sum(c["calls"].values()) == count
        us = c["us"]
        assert all(len(v) == 24 and min(v) > 0 for v in us.values())
        old, new = validate(r, controls[key])
        win = r["changes"]["selector"]
        yield {
            "model": model,
            "m": m,
            "preview_kernels": count,
            "preview_order": " ".join(a["order"]),
            "preview_us": col(median(us["full"])),
            **{
                stage + "_us": col(median(us[stage])) if stage in us else ""
                for stage in (
                    "schedule_token",
                    "gate",
                    "route",
                    "gate_route",
                    "down",
                    "reduce",
                    "down_reduce",
                )
            },
            "changed_replays": sum(v["changed"] for v in b["stability"].values()),
            "control_us": col(old),
            "retained_us": col(new),
            "accepted": int(bool(win)),
            "saved_pct": col(win["saved_pct"]) if win else "",
            "wins": win["wins"] if win else "",
            "min_capture_pct": col(min(v["saved_pct"] for v in win["by_capture"]))
            if win
            else "",
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sources", type=Path, help="Original prefill study directory before archiving"
    )
    args = p.parse_args()
    with materialize() as (history, _), materialize(ROOT / "results") as (data, tree):
        inputs = (
            history,
            data,
            args.sources or tree / "observations",
            args.sources or tree / "prototypes",
        )
        cases = list(check(*inputs))
        border = list(boundary(*inputs))
    save(args.out, "preview.csv", cases)
    save(args.out, "boundary.csv", border)
    print(
        len(cases),
        "graphs,",
        sum(v["preview_kernels"] == 3 for v in cases),
        "with three launches,",
        sum(v["accepted"] for v in cases),
        "retest wins",
    )


if __name__ == "__main__":
    main()
