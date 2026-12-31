"""Keep complete time samples separate from the frozen HC dispatch policy."""

import argparse, csv, itertools, json, math
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
from .plans import parse, route_key, GRAPHS


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def packed(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def samples(paths):
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            parse(row["key"])
            assert row["rounds"] == len(row["orders"])
            expected = 2 + int(row["aa"]) + len(row["specs"])
            assert len(row["errors"]) == expected
            assert all(
                len(pair) == 2 and all(0 <= v < 0.006 for v in pair)
                for pair in row["errors"]
            )
            for values in row["times"].values():
                assert len(values) == expected
                for v in values:
                    assert len(v) == row["rounds"] and all(
                        math.isfinite(t) and t > 0 for t in v
                    )
            yield row


def comparison(row, mode, index, control):
    v, c = row["times"][mode][index], row["times"][mode][control]
    med = 1 - median(v) / median(c)
    gains = [1 - x / y for x, y in zip(v, c, strict=True)]
    first_last = []
    for first in (True, False):
        group = [
            gain
            for gain, order in zip(gains, row["orders"], strict=True)
            if (order.index(index) < order.index(control)) == first
        ]
        if group:
            first_last.append(median(group))
    return min(med, median(gains)), sum(t > 0 for t in gains), min(first_last)


def score(row, index):
    gains = []
    for mode in row["times"]:
        for ctrl in range(2 + int(row["aa"])):
            saving, wins, order = comparison(row, mode, index, ctrl)
            gains.append(
                saving
                + 0.1 * min(0, order)
                + 0.01 * min(0, wins / row["rounds"] - 0.75)
            )
    return 0.8 * min(gains) + 0.2 * mean(gains)


def rank(paths):
    results = defaultdict(lambda: defaultdict(list))
    for row in samples(paths):
        assert row["layers"] == 1 and not row["rotate"] and not row["aa"]
        for i, v in enumerate(row["specs"], 2):
            results[row["key"]][packed(v)].append(score(row, i))

    def items(options):
        order = sorted(
            ((0.67 * min(vals) + 0.33 * mean(vals), k) for k, vals in options.items()),
            reverse=True,
        )
        return [(s, json.loads(k)) for s, k in order]

    return {k: items(t) for k, t in results.items()}


def shortlist(rankings, keep=4):
    plan = {}
    for key, ranked in rankings.items():
        arch, m, pitch = parse(key)
        assert pitch == 272
        best = ranked[:keep]
        unique = {packed(v) for s, v in best}
        for kernel, silu in itertools.product(
            ("wmma", "dot", "split", "subwave"), (True, False)
        ):
            winner = next(
                (v for s, v in ranked if v["kernel"] == kernel and v["silu"] == silu),
                None,
            )
            if winner is not None:
                unique.add(packed(winner))
        for pitch in (256, 272):
            plan[route_key(arch, m, pitch)] = [json.loads(v) for v in sorted(unique)]
    return plan


def pass_stats(row):
    assert row["aa"] and row["rounds"] >= 24 and row["rounds"] % 24 == 0
    assert len(row["specs"]) == 1
    orders = sorted(map(tuple, row["orders"]))
    assert orders == sorted(
        list(itertools.permutations(range(4))) * (row["rounds"] // 24)
    )
    modes = ("rotate",) if row["rotate"] else ("read", "warm")
    assert set(row["times"]) == set(modes)
    assert row["layers"] == (
        min(80, max(8, 131072 // parse(row["key"])[1])) if row["rotate"] else 1
    )
    checks = {}
    for mode in modes:
        speed = [median(t) for t in row["times"][mode]]
        drift = abs(1 - speed[0] / speed[1])
        required = max(0.01, 2 * drift)
        stats = [comparison(row, mode, 3, ctrl) for ctrl in (0, 1, 2)]
        lowest, wins, firstlast = (min(v) for v in zip(*stats))
        checks[mode] = dict(
            stock_us=mean(speed[:2]),
            independent_us=speed[2],
            trial_us=speed[3],
            stock_saved_pct=100 * (1 - speed[3] / mean(speed[:2])),
            independent_saved_pct=100 * (1 - speed[3] / speed[2]),
            min_saved_pct=100 * lowest,
            min_wins=wins,
            drift_pct=100 * drift,
            threshold_pct=100 * required,
            min_ordered_pct=100 * firstlast,
            passed=lowest >= required
            and wins >= 0.75 * row["rounds"]
            and firstlast > 0,
        )
    return checks


def dual(paths):
    series = []
    for path in paths:
        data = {}
        for row in samples([path]):
            key = row["key"]
            assert key not in data and row["chunk"] == 0
            data[key] = row
        series.append(data)
    assert len(series) == 2 and series[0].keys() == series[1].keys()
    for key, first in series[0].items():
        second = series[1][key]
        assert first["seed"] != second["seed"] and first["reverse"] != second["reverse"]
        assert (
            first["specs"] == second["specs"]
            and first["independent"] == second["independent"]
        )
        assert first["rotate"] == second["rotate"]
        assert all(first.get(k) == second.get(k) for k in ("clock", "timer_sha"))
        if first.get("source_sha") != second.get("source_sha"):
            raise ValueError(
                f"HC controls for {key} were collected with different code or plans"
            )
        assert len(first["source_sha"]) == 64 and first["source_sha"].isalnum()
    return {k: [s[k] for s in series] for k in series[0]}


def passed(data):
    return all(s["passed"] for r in data for s in pass_stats(r).values())


def eligible(data):
    return {
        k: v[0]["specs"][0] for k, v in data.items() if parse(k)[2] == 272 and passed(v)
    }


def summarize(records):
    checks = [pass_stats(r) for r in records]
    fields = {}
    for mode in checks[0]:
        for field in checks[0][mode]:
            vals = [t[mode][field] for t in checks]
            fn = (
                all
                if field == "passed"
                else min
                if field.startswith("min")
                else max
                if field in ("drift_pct", "threshold_pct")
                else mean
            )
            fields[mode + "_" + field] = fn(vals)
    return fields


def policy(inputs, rotates, selectors, eager=False):
    assert inputs
    assert set(rotates) == eligible(inputs).keys()
    results = []
    winners = {}
    for k, data in inputs.items():
        arch, m, pitch = parse(k)
        assert not data[0]["rotate"]
        prior = (
            None
            if arch == "gfx1151" and m in (1, 2, 4)
            else selectors.get(f"{arch}/{m}/8192/256/256")
        )
        if prior != data[0]["independent"]:
            raise ValueError(f"HC up selector changed for {k}")
        if not eager:
            assert m in GRAPHS
        spec = data[0]["specs"][0]
        rot = rotates.get(k, [])
        if rot:
            assert all(
                r["rotate"] and r["specs"] == [spec] and r["independent"] == prior
                for r in rot
            )
        active = passed(data) and (pitch == 256 or bool(rot) and passed(rot))
        if active:
            winners[k] = spec
        tested = data + rot
        stats = summarize(data)
        if rot:
            stats.update(summarize(rot))
        results.append(
            dict(
                arch=arch,
                mode="eager" if eager else "graph",
                m=m,
                n=8192,
                k=256,
                stride=pitch,
                key=k,
                baseline="p0_fused"
                if arch == "gfx1151" and m in (1, 2, 4)
                else "silu_gemm_mix",
                prior=packed(prior) if prior else "stock",
                config=packed(spec),
                kernel=spec["kernel"],
                silu=spec["silu"],
                decision="fused" if active else "independent",
                layers=rot[0]["layers"] if rot else 0,
                weights=any(r["weights"] for r in tested),
                actual=any(r["actual"] for r in tested),
                rounds=min(r["rounds"] for r in tested),
                max_rel_l2_stock=max(r["errors"][3][0] for r in tested),
                max_rel_l2_fp32=max(r["errors"][3][1] for r in tested),
                **stats,
            )
        )
    return sorted(results, key=lambda r: (r["m"], r["stride"])), winners


def publish(args, *, verbose=True):
    data = dual(args.confirm)
    rot = dual(args.rotate) if args.rotate else {}
    for batches in (data, rot):
        for samples_for_key in batches.values():
            assert all(
                sample.get("mode", "graph") == ("eager" if args.eager else "graph")
                for sample in samples_for_key
            )
    rows, winners = policy(data, rot, json.loads(args.routes.read_bytes()), args.eager)
    for r in rows:
        r.update(
            evidence="|".join(p.name for p in args.confirm),
            rotation_evidence="|".join(p.name for p in args.rotate)
            if r["layers"]
            else "",
        )
    if args.verify:
        assert winners == json.loads(args.out.read_bytes())
    else:
        save(args.out, winners)
    fields = list(dict.fromkeys(f for row in rows for f in row))
    import io

    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    payload = stream.getvalue().encode()
    if args.verify:
        assert payload == args.csv.read_bytes()
    else:
        args.csv.write_bytes(payload)
    if verbose:
        print("qualified", len(winners), "of", len(rows), "rotated", len(rot))
    return rows, winners


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("shortlist", "freeze", "rotate", "publish"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--screen", type=Path, nargs="+")
    ap.add_argument("--confirm", type=Path, nargs=2)
    ap.add_argument("--rotate", type=Path, nargs=2)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--check-plan", type=Path)
    args = ap.parse_args()
    if args.action == "publish":
        publish(args)
        return
    if args.action == "rotate":
        inputs = dual(args.confirm)
        if args.check_plan:
            assert {k: v[0]["specs"][0] for k, v in inputs.items()} == json.loads(
                args.check_plan.read_text()
            )
        result = eligible(inputs)
    else:
        rankings = rank(args.screen)
        if args.check_plan:
            expected = json.loads(args.check_plan.read_bytes())
            for k, options in expected.items():
                assert {packed(v) for _, v in rankings[k]} == {
                    packed(v) for v in options
                }
            assert set(rankings) == set(expected)
        assert rankings
        if args.action == "shortlist":
            result = shortlist(rankings)
        else:
            result = {
                k: r[0][1]
                for k, r in rankings.items()
                if args.eager or parse(k)[1] in GRAPHS
            }
    save(args.out, result)
    print(len(result), "plans")


if __name__ == "__main__":
    main()
