"""Validate graph replays, freeze paired candidates and publish held-out decisions.

Use the existing pair_plan performance tests unchanged. Also require plausible
replay metadata, both independently captured controls, BF16 repeatability,
and exact stock parity for the small decode plans.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent))
from lab1100.pair_plan import PAIRS, compare, packed, passed, rank

R = LAB / "runs"
F = R / "dec31_pairs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obj(path):
    return json.loads(path.read_text())


def save(path, value):
    content = json.dumps(value, sort_keys=True, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == content, f"Refusing to replace {path}"
        return
    path.write_text(content)


def csv_out(path, rows):
    data = io.StringIO()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(data, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.exists():
        assert path.read_text() == data.getvalue(), f"Refusing to replace {path}"
        return
    path.write_text(data.getvalue())


def family(key):
    pair = tuple(map(int, key.split("/")[2:4]))
    return next(f for f in PAIRS if pair in PAIRS[f])


def reference(key, routes):
    arch, m, n, aux, k, s, b = key.split("/")
    return [
        routes.get(f"{arch}/{m}/{cols}/{k}/{pitch}")
        for cols, pitch in ((n, s), (aux, b))
    ]


def validate(row, *, routes, require_one):
    m, n, b, k, s, aux = row["shape"]
    key = row["key"]
    assert key == f"gfx1151/{m}/{n}/{b}/2048/2112/2112"
    assert k == 2048 and s == aux == 2112
    assert row["clock"] == "hip_event_per_replay"
    assert row["aa"] and row["prior"] == reference(key, routes)
    methods = len(row["specs"]) + 3
    rounds = row["rounds"]
    assert len(row["orders"]) == rounds
    assert all(sorted(p) == list(range(methods)) for p in row["orders"])
    assert len(row["errors"]) == len(row["bits"]) == len(row["repeat_bits"]) == methods
    assert row["bits"][:2] == [[0, 0], [0, 0]]
    assert all(
        len(pair) == 2
        and all(
            type(v) is int and 0 <= v <= m * width * row["layers"]
            for v, width in zip(pair, (n, b), strict=True)
        )
        for pair in row["bits"] + row["repeat_bits"]
    )
    assert not any(map(any, row["repeat_bits"]))
    assert all(
        len(errors) == 4
        and all(
            0 <= e < limit
            for e, limit in zip(errors, (0.006, 0.006, 0.003, 0.003), strict=True)
        )
        for errors in row["errors"]
    )
    for mode in ("rotate",) if row["layers"] > 1 else ("read", "warm"):
        values = row[mode]
        assert len(values) == methods
        assert all(
            len(a) == rounds and all(0 < v < math.inf for v in a) for a in values
        )
    if require_one:
        assert rounds >= 24 and rounds % 24 == 0 and methods == 4
        assert sorted(map(tuple, row["orders"])) == sorted(
            list(itertools.permutations(range(4))) * (rounds // 24)
        )
        if row["layers"] > 1:
            assert row["layers"] == (10 if family(key) == "qsa" else 30)
            assert row["weights"] == {
                "source": f"dec31/bf16/pairs/{m}.safetensors",
                "sha256": sha(R / f"dec31/bf16/pairs/{m}.safetensors"),
                "tp": 2 if n < 9000 else 1,
                "rank": row["rank"] if n < 9000 else None,
            }
        else:
            assert not row["weights"] and row["rank"] is None


def load(path, plan, routes, require_one=True):
    records = {}
    plans = obj(plan)
    digest = sha(plan)
    wanted = obj(routes)
    route_hash = sha(routes)
    sources = path.with_suffix(".sources.json")
    source_hash = None
    if sources.exists():
        source_hash = sha(sources)
        identity = obj(sources)
        assert identity["base_sha256"] == sha(F / "base.zip")
        assert identity["clock"] == "hip_event_per_replay"
        assert "gfx1151" in identity["device"] and identity["sources"]
    else:
        # Only the original nomination screens predate the sidecar.
        assert not require_one and path.name in ("prior0.jsonl", "prior1.jsonl")
    for row in map(json.loads, path.read_text().splitlines()):
        key = row["key"]
        assert row.get("sources_hash") == source_hash
        assert row["plan_hash"] == digest and row["routes_hash"] == route_hash
        assert key not in records and row["specs"] == plans[key]
        validate(row, routes=wanted, require_one=require_one)
        records[key] = row
    assert records.keys() == plans.keys(), plans.keys() - records.keys()
    return records


def decision(data):
    assert len(data) == 2
    a, b = data
    assert (
        a["key"] == b["key"] and a["specs"] == b["specs"] and a["prior"] == b["prior"]
    )
    assert a["seed"] != b["seed"] and a["reverse"] != b["reverse"]
    assert a.get("sources_hash") == b.get("sources_hash")
    assert a["rounds"] == b["rounds"]
    assert a["layers"] == b["layers"]
    if a["layers"] > 1:
        assert [a["rank"], b["rank"]] == [0, 1]
    if a["shape"][0] <= 8 and any(any(r["bits"][3]) for r in data):
        return "small_m_parity"
    return "pass" if all(passed(r) for r in data) else "timing"


def freeze(args):
    from adapter import MODULES

    plans = {}
    backup = {}
    for name in args.fixed:
        base = obj(F / f"{name}.json")
        assert not (base.keys() & plans.keys())
        assert all(len(v) == 1 for v in base.values())
        plans.update(base)
    for source in args.screen:
        data = [
            load(
                F / f"{source}{i}.jsonl", F / f"{source}.valid.json", args.routes, False
            )
            for i in range(2)
        ]
        for key in data[0]:
            assert key not in plans
            a, b = (d[key] for d in data)
            assert a["seed"] != b["seed"] and a["reverse"] != b["reverse"]
            options = []
            for index, spec in enumerate(a["specs"], 3):
                if a["shape"][0] <= args.native_through and any(
                    r["bits"][index] != [0, 0] for r in (a, b)
                ):
                    continue
                gains = [rank(r, index) for r in (a, b)]
                score = 0.75 * min(gains) + 0.25 * median(gains)
                options.append((score, packed(spec)))
            if options:
                best, choice = max(options)
                plans[key] = [json.loads(choice)]
                print(key, round(100 * best, 2), plans[key][0]["config"]["kernel"])
                if (
                    args.backup
                    and a["shape"][0] <= 16
                    and plans[key][0]["config"]["kernel"] in MODULES
                ):
                    compatible = [
                        (s, p)
                        for s, p in options
                        if json.loads(p)["config"]["kernel"] not in MODULES
                    ]
                    if compatible:
                        _, spec = max(compatible)
                        backup[key] = [json.loads(spec)]
            else:
                print(key, "no exact candidate")
    assert plans
    save(F / f"{args.run}.json", plans)
    print("frozen", len(plans))
    if args.backup:
        save(F / f"{args.backup}.json", backup)
        print("additional existing-worker challengers", len(backup))


def holds(args, stage):
    name = args.run
    plan = F / (name + (".rotation" if stage == "rotate" else "") + ".json")
    raw = [load(F / f"{name}.{stage}{i}.jsonl", plan, args.routes) for i in range(2)]
    return {k: [r[k] for r in raw] for k in raw[0]}


def rotate(args):
    validation = holds(args, "confirm")
    passed_keys = {
        k: rows[0]["specs"]
        for k, rows in validation.items()
        if decision(rows) == "pass"
    }
    save(F / (args.run + ".rotation.json"), passed_keys)
    print("isolated", Counter(decision(rows) for rows in validation.values()))
    for key in sorted(passed_keys):
        print(key)


def controls(records):
    out = {}
    for mode in ("rotate",) if records[0]["layers"] > 1 else ("read", "warm"):
        out[mode + "_max_drift_pct"] = 100 * max(
            abs(1 - median(r[mode][0]) / median(r[mode][1])) for r in records
        )
        for i, label in enumerate(("stock", "repeat", "single", "paired")):
            out[mode + "_" + label + "_us"] = median(
                median(r[mode][i]) for r in records
            )
        for label, cmp in (("stock", (0, 1)), ("single", (2,))):
            metrics = [compare(r, 3, j, mode) for r in records for j in cmp]
            for what, values in zip(
                ("pct", "hit_rate", "order_pct"),
                zip(*metrics, strict=True),
                strict=True,
            ):
                out[f"{mode}_vs_{label}_{what}"] = (
                    1 if what == "hit_rate" else 100
                ) * min(values)
    return out


def publish(args):
    validation = holds(args, "confirm")
    eligible = {key for key, rows in validation.items() if decision(rows) == "pass"}
    rotation = holds(args, "rotate") if eligible else {}
    assert rotation.keys() == eligible
    directory = F / args.run
    directory.mkdir(exist_ok=True)
    winners = {f: {} for f in PAIRS}
    exact = {f: {} for f in PAIRS}
    rows = []
    for key, records in sorted(validation.items()):
        first = records[0]
        result = "isolated_" + decision(records)
        modes = controls(records)
        layers = rotation.get(key, [])
        if layers:
            assert layers[0]["specs"] == first["specs"]
            assert layers[0]["prior"] == first["prior"]
            assert layers[0]["sources_hash"] == first["sources_hash"]
            assert len({r["seed"] for r in records + layers}) == 4
            result = "rotation_" + decision(layers)
            modes.update(controls(layers))
        all_runs = records + layers
        counts = [sum(r["bits"][3][j] for r in all_runs) for j in range(2)]
        independent = [sum(r["bits"][2][j] for r in all_runs) for j in range(2)]
        rel2 = max(max(r["errors"][3][:2]) for r in all_runs)
        fp32 = max(max(r["errors"][3][2:]) for r in all_runs)
        m, n, b, *_ = first["shape"]
        (spec,) = first["specs"]
        fam = family(key)
        selected = result == "rotation_pass"
        if selected:
            winners[fam][key] = spec
            if not any(counts):
                exact[fam][key] = spec
        rows.append(
            {
                "key": key,
                "family": fam,
                "m": m,
                "n": n,
                "aux": b,
                "tp": 2 if n < 9000 else 1,
                "selected": int(selected),
                "decision": result,
                "kind": spec["config"]["kernel"],
                "max_rel_l2_vs_stock": rel2,
                "max_rel_l2_vs_fp32_sample": fp32,
                "bit_mismatch_main": counts[0],
                "bit_mismatch_aux": counts[1],
                "independent_bit_mismatch_main": independent[0],
                "independent_bit_mismatch_aux": independent[1],
                "values": sum(r["layers"] * m * (n + b) for r in all_runs),
                "evidence": args.run,
                "routes_hash": first["routes_hash"],
                "sources_hash": first["sources_hash"],
                "spec": packed(spec),
                "prior": packed(first["prior"]),
                **modes,
            }
        )
    for fam in PAIRS:
        save(directory / f"{fam}_pair_routes.json", winners[fam])
        save(directory / f"{fam}_pair_routes_exact.json", exact[fam])
        print(fam, "selected", len(winners[fam]), "exact", len(exact[fam]))
    csv_out(directory / "decisions.csv", rows)
    print(Counter(r["decision"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "rotate", "publish"))
    p.add_argument("run")
    p.add_argument("--routes", type=Path, default=R / "isa_base/routes.json")
    p.add_argument("--screen", nargs="+", default=[])
    p.add_argument("--fixed", nargs="+", default=[])
    p.add_argument("--native-through", type=int, choices=(8, 16, 512), default=8)
    p.add_argument(
        "--backup", help="Keep a compatible alternative for small custom finalists"
    )
    args = p.parse_args()
    globals()[args.action](args)
