"""Tie each holdout to its portable ISA, poisoned replay and hardware counters."""

import csv
import io
import json
from contextlib import redirect_stdout
from statistics import mean

from .native import compact, pair, pipeline, verify
from .report import comparisons, held, read
from .targets import ROOT, write


def standalone(spec):
    if spec["kernel"] == "vector_store":
        return spec
    if spec["width"] == 22:
        return pair(spec)
    if spec["schedule"]:
        return pipeline(spec)
    return compact(spec)


def explain(trial, records, names):
    failures = []
    for run, row, stats in zip(names, records, trial, strict=True):
        for mode, ref, gain, wins, order, drift in stats["checks"]:
            reasons = []
            if gain < 0.02:
                reasons.append("gain below 2%")
            elif gain < 2 * drift:
                reasons.append("gain below twice stock drift")
            if order <= 0:
                reasons.append("lost one order")
            if wins < row["rounds"] * 0.75:
                reasons.append(f"{wins}/{row['rounds']} pairs won")
            if reasons:
                reference = {
                    0: "stock",
                    -1: "stock repeat",
                    len(row["specs"]) - 1: "incumbent",
                }
                failures.append(
                    {
                        "run": run,
                        "mode": mode,
                        "control": reference.get(ref, "matched scalar"),
                        "reasons": reasons,
                    }
                )
    return failures


def save_table(ranked):
    rows = []
    for result in ranked:
        row = {
            "key": result["key"],
            "private_decision": result["decision"],
            "runs": " ".join(result["runs"]),
            "spec": json.dumps(result["spec"], sort_keys=True),
            "minimum_saved_pct": round(result["minimum"] * 100, 4),
            "wave_stores": result["wave_stores"],
            "vgpr": result["vgpr"],
            "lds_bytes": result["lds_bytes"],
            "failed_checks": json.dumps(result["failed_checks"]),
        }
        for mode in ("evicted", "hot"):
            row.update({f"{mode}_{k}": round(v, 4) for k, v in result[mode].items()})
        rows.append(row)
    with (ROOT / "outcomes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify()
    replay = {r["key"]: r for r in read("native_replay")}
    plan = json.loads((ROOT / "native.json").read_bytes())
    assert replay.keys() == plan.keys()
    for key, record in replay.items():
        assert record["tests"][1:] == plan[key]
        extras = record["extras"]
        assert "invalid" not in extras
        if key == "gfx1151/512/8192/256/256":
            for phase in ("finite", "tie", "unit_tie", "negative_tie", "special"):
                assert len(extras[phase]) == len(record["tests"]) and not any(
                    extras[phase]
                )
        _, _, _, k, stride = key.split("/")
        assert set(record["pitch_errors"]) == {stride, str(int(k) + 64)}
        for errors in record["pitch_errors"].values():
            assert len(errors) == len(record["tests"])
            assert all(exact and a < 0.003 and b < 0.006 for a, b, exact in errors)
    with (ROOT / "pmc_native/by_shape.csv").open() as f:
        counters = list(csv.DictReader(f))
    native = read("native_isa")
    results = []
    for label, names in (
        ("frozen", ("hold0", "hold1")),
        ("native_hold", ("native0", "native1")),
        ("pair_hold", ("pair0", "pair1")),
    ):
        with redirect_stdout(io.StringIO()):
            held(names)
        source = read(label + "_isa")
        a, b = ({r["route"]: r for r in read(tag)} for tag in names)
        for key in a:
            records = [a[key], b[key]]
            trial = [comparisons(record, 1) for record in records]
            spec = trial[0]["spec"]
            cfg = standalone(spec)
            assert cfg in replay[key]["tests"]
            (origin,) = [r for r in source if r["key"] == key and r["spec"] == spec]
            (lowered,) = [r for r in native if r["key"] == key and r["spec"] == cfg]
            st = lowered["stats"]
            assert origin["stats"]["digest"] == st["digest"]
            (pmc,) = [
                r
                for r in counters
                if r["route"] == key and json.loads(r["spec"]) == cfg
            ]
            assert int(pmc["replays"]) >= 3 and int(float(pmc["Scratch_Size"])) == 0
            assert int(pmc["kernels"]) == 1 and int(float(pmc["Grid_Size"])) == (
                float(pmc["SQ_WAVES_sum"]) * 32
            )
            stores = st["stores"] * float(pmc["SQ_WAVES_sum"])
            width = 2 if cfg.get("exchange") or cfg.get("group_tile_m") == 256 else 4
            assert (
                stores
                == float(pmc["SQ_INSTS_TEX_STORE_sum"])
                == (a[key]["m"] * a[key]["n"] / (32 * width))
            )
            result = {
                "key": key,
                "runs": names,
                "spec": cfg,
                "passed": all(q["passed"] for q in trial),
                "minimum": min(q["score"] for q in trial),
                "checks": [q["checks"] for q in trial],
                "failed_checks": explain(trial, records, names),
                "isa": st["digest"],
                "vgpr": st["vgpr_count"],
                "lds_bytes": st["group_segment_fixed_size"],
                "wave_stores": int(stores),
            }
            assert result["passed"] == (not result["failed_checks"])
            work = 2 * a[key]["m"] * a[key]["n"] * a[key]["k"] / 1e6
            for mode, name in enumerate(("evicted", "hot")):
                times = list(
                    map(mean, zip(*(q["times"][mode] for q in trial), strict=True))
                )
                result[name] = {
                    "stock_us": times[0],
                    "stock_repeat_us": times[1],
                    "matched_us": times[2],
                    "incumbent_us": times[-2],
                    "candidate_us": times[-1],
                    "tflops": work / times[-1],
                }
            results.append(result)
    ranked = sorted(results, key=lambda x: x["minimum"], reverse=True)
    selected = {}
    for r in ranked:
        r["decision"] = "rejected"
        if r["passed"]:
            r["decision"] = "alternate" if r["key"] in selected else "nominee"
            selected.setdefault(r["key"], [r["spec"]])
        print(
            r["key"],
            r["runs"][0],
            "PASS" if r["passed"] else "fail",
            round(r["minimum"] * 100, 2),
            *[round(r[k]["candidate_us"], 2) for k in ("evicted", "hot")],
        )
    write("accepted", selected)
    save_table(ranked)
    (ROOT / "evidence.json").write_text(
        json.dumps(ranked, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
