"""Select exact gfx1201 routes from paired, independent validation runs."""

import argparse
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ("first", "repeat")


def metrics(row, mode, name, ref="vllm"):
    a, b = row[mode][name], row[mode][ref]
    deltas = [1 - x / y for x, y in zip(a, b, strict=True)]
    return st.median(a) / st.median(b), st.median(deltas), sum(v > 0 for v in deltas)


def passed(row, mode, name, against="vllm"):
    ratio, paired, wins = metrics(row, mode, name, against)
    rounds = len(row[mode][name])
    if rounds < 24:
        return False
    if against == "vllm":
        return ratio <= 0.99 and paired >= 0.01 and wins >= 0.75 * rounds
    return ratio < 1 and paired > 0 and wins > rounds / 2


def choose(rows, modes, default="vllm"):
    def qualifies(name):
        for row in rows:
            for mode in modes:
                if not passed(row, mode, name):
                    return False
                if name != "previous" and not passed(row, mode, name, "previous"):
                    return False
                if default not in ("vllm", name) and not passed(
                    row, mode, name, default
                ):
                    return False
        return True

    eligible = [name for name in rows[0]["config"] if qualifies(name)]

    def cost(name):
        return st.geometric_mean(metrics(r, m, name)[0] for r in rows for m in modes)

    return min(eligible, key=cost, default=default)


def load(tag):
    runs = defaultdict(list)
    for gpu in (0, 1):
        with open(f"{tag}-{gpu}.jsonl") as f:
            for line in f:
                r = json.loads(line)
                if r["gpu"] != gpu:
                    raise ValueError("Device identity mismatch")
                runs[r["id"], r["m"]].append(r)
    return runs


def write(path, items):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def evidence(row, mode, policy, name, route):
    timing = row[mode]
    old = st.median(timing["previous"])
    base = st.median(timing["vllm"])
    actual = st.median(timing[name])
    ratio, paired, wins = metrics(row, mode, name)
    _, prior_paired, prior_wins = metrics(row, mode, name, "previous")
    err = row["errors"][name]
    return {
        "id": row["id"],
        "m": row["m"],
        "gpu": row["gpu"],
        "mode": policy,
        "route": route,
        "rounds": len(timing[name]),
        "vllm_us": round(base, 5),
        "previous_us": round(old, 5),
        "selected_us": round(actual, 5),
        "saved_pct": round(100 * (1 - ratio), 5),
        "paired_pct": round(100 * paired, 5),
        "wins": wins,
        "previous_paired_pct": round(100 * prior_paired, 5),
        "previous_wins": prior_wins,
        "full_l2": round(err[0], 8),
        "fp32_l2": round(err[1], 8),
    }


def summarize(entries, title):
    result = {"m": title, "cases": len(entries)}
    for mode in ("default", "repeat"):
        counts = Counter(r[mode] for r in entries)
        for kernel in ("wmma", "dot", "local_k", "prefetch", "vllm"):
            result[f"{mode}_{kernel}"] = counts[kernel]
        result[f"{mode}_new"] = sum(r["added_" + mode] for r in entries)
        result[f"{mode}_lost"] = sum(r["lost_" + mode] for r in entries)
    for mode in ("original", "first", "hot", "repeat"):
        result[mode + "_saved_pct"] = round(
            100 * (1 - st.geometric_mean(r[mode + "_ratio"] for r in entries)), 4
        )
    return result


def publish(runs):
    routes = []
    data = []
    stats = []
    names = {}
    presets = {}
    counts = Counter()

    def label(config):
        if config is None:
            return "vllm"
        key = json.dumps(config, sort_keys=True)
        if key not in names:
            kind = config["kernel"]
            counts[kind] += 1
            code = f"{kind}_{counts[kind]:02d}"
            names[key] = code
            presets[code] = config
        return names[key]

    with (ROOT / "baseline.csv").open() as f:
        catalog = list(csv.DictReader(f))
    expected = {(int(r["id"]), int(r["m"])) for r in catalog}
    if set(runs) != expected:
        raise ValueError(
            f"Missing {len(expected - set(runs))} cases or unknown dimensions"
        )
    for item in catalog:
        sid, m, n, k = [int(item[axis]) for axis in ("id", "m", "n", "k")]
        rows = runs[sid, m]
        if (
            len(rows) != 2
            or {r["gpu"] for r in rows} != {0, 1}
            or rows[0]["config"] != rows[1]["config"]
        ):
            raise ValueError(f"Incompatible GPU measurements for {(m, n, k)}")
        prev = item["route"] != "vllm"
        if any((r["n"], r["k"]) != (n, k) or r["prior_route"] != prev for r in rows):
            raise ValueError("Mismatched reference grid")
        if any(
            not (a < 0.006 and b < 0.003) for r in rows for a, b in r["errors"].values()
        ):
            raise ValueError("Rejected numerical error")
        normal = choose(rows, MODES)
        repeated = choose(rows, ("repeat",), normal)
        public = {"m": m, "n": n, "k": k}
        rec = {"m": m}
        for key, name in (("default", normal), ("repeat", repeated)):
            cfg = rows[0]["config"].get(name)
            public[key] = label(cfg)
            rec[key] = cfg["kernel"] if cfg else "vllm"
            rec["added_" + key] = not prev and cfg is not None
            rec["lost_" + key] = prev and cfg is None
        routes.append(public)
        for mode, policy, name in (
            ("first", "first", normal),
            ("repeat", "hot", normal),
            ("repeat", "repeat", repeated),
        ):
            rec[policy + "_ratio"] = st.geometric_mean(
                metrics(r, mode, name)[0] for r in rows
            )
            if policy == "repeat" and repeated == normal:
                continue
            for r in rows:
                data.append(
                    evidence(
                        r,
                        mode,
                        policy,
                        name,
                        public["repeat" if policy == "repeat" else "default"],
                    )
                )
        rec["original_ratio"] = (
            st.geometric_mean(metrics(r, "repeat", "previous")[0] for r in rows)
            if prev
            else 1
        )
        stats.append(rec)
    summary = [
        summarize([r for r in stats if r["m"] == m], m)
        for m in sorted({r["m"] for r in stats})
    ]
    summary.append(summarize([r for r in stats if r["m"] not in (5, 6, 7)], "powers"))
    summary.append(summarize(stats, "all"))
    write("routes.csv", routes)
    write("measurements.csv", data)
    write("dispatch_summary.csv", summary)
    Path("presets.json").write_text(json.dumps(presets, indent=2) + "\n")
    print(summary[-1])
    print("Configurations", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="final")
    publish(load(parser.parse_args().tag))
