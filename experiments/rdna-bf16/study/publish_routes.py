"""Select on the first run, then require a repeat win in both cache regimes."""

import csv, json, sys
from statistics import median
from pathlib import Path
from collections import Counter

root = Path(__file__).parent
runs = root / "runs"
shapes = list(csv.DictReader((root / "sweep_shapes.csv").read_text().splitlines()))
arches = ["1100", "1151", "1201"]


def read(tag, arch):
    data = {}
    for suf in [""] if arch == "1151" else ["-0", "-1"]:
        path = runs / (tag + arch + suf + ".jsonl")
        info = json.loads(path.with_suffix(".json").read_text())
        assert info["arch"] == "gfx" + arch and info["seed"] == (
            48033 if tag == "screen" else 88471
        )
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = f"{r['id']}/{r['m']}"
            shape = shapes[r["id"]]
            assert (int(shape["n"]), int(shape["k"])) == (r["n"], r["k"])
            assert key not in data and r["arch"] == info["arch"]
            assert all(a < 0.003 and b < 0.006 for a, b in r["errors"])
            data[key] = (r, info)
    return data


def score(r, i, verify=False):
    gain = []
    for mode in ["cold", "warm"]:
        base, test = r[mode][0], r[mode][i]
        assert len(base) == len(test) == (24 if verify else 8)
        if sum(a > b for a, b in zip(base, test)) < 0.75 * len(base):
            return 0
        gain.extend(
            [
                1 - median(test) / median(base),
                median(1 - b / a for a, b in zip(base, test)),
            ]
        )
    return min(gain)


def shortlist(data):
    plan = {}
    for key, (r, _) in data.items():
        gain, i = max((score(r, i), i) for i in range(1, len(r["configs"]) + 1))
        if gain >= 0.02:
            plan[key] = [r["configs"][i - 1]]
    return plan


def publish():
    routes = {}
    rows = []
    for arch in arches:
        data = read("screen", arch)
        plan = shortlist(data)
        trial = read("verify", arch)
        assert len(data) == 644 and trial.keys() == plan.keys()
        for key, (r, info) in data.items():
            m, n, k, s = (r[f] for f in ("m", "n", "k", "stride"))
            state = "screen fallback"
            if key in trial:
                t, v = trial[key]
                assert t["configs"] == plan[key] and t["stride"] == s
                assert arch == "1151" or info["device"] != v["device"]
                r, info = t, v
                state = "verify fallback"
                if score(t, 1, True) >= 0.03:
                    state = "selected"
                    routes[f"gfx{arch}/{m}/{n}/{k}/{s}"] = t["configs"][0]
            i = (
                1
                if key in trial
                else max(range(1, len(r["configs"]) + 1), key=lambda j: score(r, j))
            )
            row = dict(
                arch=r["arch"],
                id=r["id"],
                m=m,
                n=n,
                k=k,
                stride=s,
                source=shapes[r["id"]]["source"],
                state=state,
                run=Path(info["output"]).name,
                kernel=r["configs"][i - 1]["kernel"],
            )
            for mode in ["cold", "warm"]:
                a, b = r[mode][0], r[mode][i]
                row[mode + "_vllm_us"] = round(median(a), 3)
                row[mode + "_candidate_us"] = round(median(b), 3)
                row[mode + "_saved_pct"] = round(100 * (1 - median(b) / median(a)), 2)
                row[mode + "_wins"] = sum(x > y for x, y in zip(a, b))
            size = 2 * (m * k + n * k + m * n)
            us = median(r["cold"][i if state == "selected" else 0])
            floor = max(
                size / (1000 * info["copy_gbs"]),
                2 * m * n * k / (1e6 * max(info["gemm_tflops"])),
            )
            row.update(
                dispatch_gbs=round(size / us / 1000, 1),
                dispatch_proxy_pct=round(100 * floor / us, 1),
            )
            rows.append(row)
        wins = [
            r for r in rows if r["arch"] == "gfx" + arch and r["state"] == "selected"
        ]
        print(
            arch,
            len(plan),
            len(wins),
            Counter(r["m"] for r in wins),
            Counter(r["kernel"] for r in wins),
            [
                median(r[col] for r in wins)
                for col in ("cold_saved_pct", "warm_saved_pct", "dispatch_proxy_pct")
            ]
            if wins
            else [],
        )
    assert len(routes) == sum(r["state"] == "selected" for r in rows)
    (root / "rdna_linear/routes.json").write_text(
        json.dumps(routes, sort_keys=True, indent=2) + "\n"
    )
    with (runs / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["arch"], r["id"], r["m"])))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        publish()
    for arch in sys.argv[1:]:
        data = read("screen", arch)
        assert len(data) == 644
        plan = shortlist(data)
        print(arch, len(plan))
        (runs / f"plan{arch}.json").write_text(json.dumps(plan))
