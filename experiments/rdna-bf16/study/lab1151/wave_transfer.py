"""Transfer the measured compact-head choices to other heads before qualification."""

import csv, json, sys
from collections import defaultdict
from pathlib import Path
from wave_sweep import entries, runs


def pack(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def seeds():
    rows = defaultdict(dict)
    for record in entries(["wave_fast", "wave_final"]):
        m = record["m"]
        if m not in (32, 64):
            continue
        ctrl = {v["group"]: v["us"] for v in record["results"] if v["spec"] == "vllm"}
        for v in record["results"]:
            c = v["spec"]
            if not isinstance(c, dict):
                continue
            assert c["kernel"] == "wave_k" and v["rel_l2"] < 0.003
            s = pack(c)
            ratio = v["us"] / ctrl[v["group"]]
            # Repeated candidates use the weaker observation.
            rows[m][s] = max(rows[m].get(s, 0), ratio)
    result = {}
    for m, observed in rows.items():
        ranking = sorted(observed, key=observed.get)
        diverse = []
        for key in ranking:
            cfg = json.loads(key)
            if observed[key] > 1.01:
                continue
            group = (
                cfg["tile_m"],
                cfg["stage_k"],
                cfg["waves_k"],
                cfg.get("direct_a"),
                cfg.get("distributed", 0),
            )
            if group not in diverse:
                diverse.append(group)
        result[m] = []
        seen = set()
        for key in ranking:
            cfg = json.loads(key)
            group = (
                cfg["tile_m"],
                cfg["stage_k"],
                cfg["waves_k"],
                cfg.get("direct_a"),
                cfg.get("distributed", 0),
            )
            if len(result[m]) >= 8 or observed[key] >= 1.01:
                break
            if group not in seen or len(result[m]) < 4:
                result[m].append(cfg)
                seen.add(group)
        print(
            m,
            len(observed),
            len(result[m]),
            round(100 * (1 - observed[ranking[0]]), 2),
            len(diverse),
        )
    assert result.keys() == {32, 64}
    return result


def transfer():
    choices = seeds()
    table = {}
    with (runs.parents[1] / "tuning_shapes.csv").open() as f:
        for row in csv.DictReader(f):
            sid, n, k = map(int, (row["id"], row["n"], row["k"]))
            if row["kind"] != "head" or sid not in (
                0,
                1,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
            ):
                continue
            pitches = [k, k + 64] if sid in (4, 5, 10, 11, 12, 13) else [k]
            for pitch in pitches:
                for m, opts in choices.items():
                    valid = [
                        s
                        for s in opts
                        if not k % (s["stage_k"] * s["waves_k"]) and not n % s["tile_n"]
                    ]
                    if valid:
                        table[f"gfx1151/{m}/{n}/{k}/{pitch}"] = valid
    return table


def prune():
    table = json.loads((runs / "wave_transfer_raw.json").read_bytes())
    groups = defaultdict(list)
    with (runs / "isa_wave_transfer.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["key"], r["spec"]].append(r)
    result = {}
    for key, options in table.items():
        for cfg in options:
            rows = groups[key, pack(cfg)]
            assert rows and all(
                int(r["wmma"]) > 0 and int(r["wavefront_size"]) == 32 for r in rows
            )
            if not any(
                int(r[field])
                for r in rows
                for field in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                    "private_segment_fixed_size",
                )
            ):
                result.setdefault(key, []).append(cfg)
    return result


if __name__ == "__main__":
    phase = sys.argv[1]
    jobs = transfer() if phase == "raw" else prune()
    assert jobs
    dest = runs / ("wave_transfer_" + ("raw" if phase == "raw" else "grid") + ".json")
    dest.write_text(json.dumps(jobs, indent=2, sort_keys=True) + "\n")
    print(dest.name, len(jobs), sum(map(len, jobs.values())))
