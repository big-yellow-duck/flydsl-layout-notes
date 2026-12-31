"""Audit both independent confirmations, publish an eager table, retain rejected rows."""

from collections import Counter
from pathlib import Path
import re
from statistics import mean
import argparse, csv, json, hashlib
from integration.bench_heads import result
from .search import SIZES, ROWS, freeze

root = Path(__file__).resolve().parents[1]


def evidence(path, arch, signature, logits_sig=None, incumbents=None):
    records = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        assert r["plan_sha"] == signature and r["arch"] == arch
        assert r["key"] not in records and r["rounds"] >= 24 and r["rounds"] % 6 == 0
        if logits_sig:
            assert r["stage"] == "capped" and r["logits_sha"] == logits_sig
            assert r["epilogue_max_abs"] < 1e-4
            assert r["skip_gather"] == (SIZES[r["id"]][0] == 100512)
            blocks = r["blocks"]
            expected = {"stock", "prior"}
            if incumbents is not None:
                old, signature0 = incumbents
                assert r["incumbent_sha"] == signature0 and r.get(
                    "incumbent"
                ) == old.get(r["key"])
                if r["key"] in old:
                    expected.add("incumbent")
            else:
                assert not r.get("incumbent")
            assert set(blocks) == expected
            r["summary"] = blocks["stock"]["summary"]
            r["softcap_l2"] = r["relative_l2"]
        else:
            assert r["stage"] == "confirm"
            blocks = {"stock": r}
        passed = not r["changed_argmax_rows"]
        if r["spec"].get("fast_cap"):
            passed &= not r["stress_changed"] and r["stress_relative"] < 2e-5
        for block in blocks.values():
            assert len(block["cold"]) == len(block["warm"]) == 3
            assert all(
                len(q) == r["rounds"] and min(q) > 0
                for q in block["cold"] + block["warm"]
            )
            summary = result(block["cold"], block["warm"])
            assert block["summary"] == summary
            passed &= all(q["pass"] for q in summary.values())
        assert r["passed"] == passed
        assert max(r["softcap_l2"], r["relative_l2"], r["sample_l2_fp32"]) < 2e-5
        records[r["key"]] = r
    return records


def publish(
    arch, save, capped=False, extra=False, refine=False, stable=False, pressure=False
):
    base = root / ("lab" + arch[3:])
    runs = base / "runs"
    dest = runs / "fp32"
    dest.mkdir(exist_ok=True)
    if arch == "gfx1151":
        screens = [runs / "fscreen.jsonl"]
        planfile = runs / "fplan.json"
        trials = [runs / ("fconfirm_" + code + ".jsonl") for code in ("a", "b")]
    else:
        screens = [dest / ("screen" + str(i) + ".jsonl") for i in (0, 1)]
        planfile = dest / "plan.json"
        trials = [dest / ("confirm" + str(i) + ".jsonl") for i in (0, 1)]
    if pressure:
        assert arch == "gfx1151" and not extra and (not capped or (stable and refine))
    source = "capped" if capped else "logits"
    logits_sig = None
    sig = hashlib.sha256(planfile.read_bytes()).hexdigest()
    matrix = {
        f"{arch}/{m}/{n}/{k}/{k}": (sid, m, n, k)
        for sid, (n, k) in SIZES.items()
        for m in ROWS
    }
    plan = json.loads(planfile.read_bytes())
    assert plan == freeze(screens)
    assert set(plan) == set(matrix)
    extras = {}
    if capped:
        from .search import make_plan

        dest = runs / "capped"
        trials = [dest / ("confirm" + str(i) + ".jsonl") for i in (0, 1)]
        logits = (
            runs / "isa_base" if pressure else base / "rdna_linear"
        ) / "logits_eager_routes.json"
        prior = json.loads(logits.read_bytes())
        logits_sig = hashlib.sha256(logits.read_bytes()).hexdigest()
        assert all(plan[k] == v for k, v in prior.items())
        if extra:
            extrapath = dest / "extra_plan.json"
            extras = make_plan(plan, json.loads(extrapath.read_bytes()))
        plan = make_plan(plan)
    a, b = (evidence(p, arch, sig, logits_sig) for p in trials)
    assert set(a) == set(b) == set(plan)
    if extras:
        esig = hashlib.sha256(extrapath.read_bytes()).hexdigest()
        for idx, records in enumerate((a, b)):
            supplement = evidence(dest / f"extra{idx}.jsonl", arch, esig, logits_sig)
            assert supplement.keys() == extras.keys()
            assert not (
                {r["seed"] for r in records.values()}
                & {r["seed"] for r in supplement.values()}
            )
            records.update(supplement)
        plan.update(extras)
    matrix = {k: v for k, v in matrix.items() if k in plan}
    assert set(matrix) == set(plan)
    devices = []
    for records in (a, b):
        names = {it["device"] for it in records.values()}
        assert len(names) == 1
        properties = names.pop()
        address = tuple(
            re.search(rf"pci_{field}_id=(\d+)", properties)[1]
            for field in ["domain", "bus", "device"]
        )
        devices.append(address)
    assert len(set(devices)) == (1 if arch == "gfx1151" else 2), devices
    screening_seeds = {
        json.loads(s)["seed"] for p in screens for s in p.read_text().splitlines()
    }
    replacements = set()
    if refine:
        assert arch == "gfx1151" and capped and not extra
        old = {k: v for k, v in plan.items() if a[k]["passed"] and b[k]["passed"]}
        archived = dest / "incumbent.json"
        assert old == json.loads(archived.read_bytes())
        inc_sig = hashlib.sha256(archived.read_bytes()).hexdigest()
        path = runs / "head_challenge.json"
        challengers = json.loads(path.read_bytes())
        assert challengers and challengers.keys() <= plan.keys()
        sig = hashlib.sha256(path.read_bytes()).hexdigest()
        sets = [
            evidence(dest / f"refine{i}.jsonl", arch, sig, logits_sig, (old, inc_sig))
            for i in (0, 1)
        ]
        assert all(part.keys() == challengers.keys() for part in sets)
        review = []
        for key, recipe in challengers.items():
            x, y = [v[key] for v in sets]
            assert x["seed"] != y["seed"] and x["reverse"] != y["reverse"]
            assert not {x["seed"], y["seed"]} & {
                a[key]["seed"],
                b[key]["seed"],
                832451,
                852193,
            }
            offer = dict(recipe, kernel="capped_wmma")
            assert x["spec"] == y["spec"] == offer
            assert x["prior"] == y["prior"] == prior.get(key)
            accepted = x["passed"] and y["passed"]
            review.append(
                dict(
                    key=key,
                    accepted=accepted,
                    previous=key in old,
                    reference="incumbent" if key in old else "prior",
                    min_replacement_gain=min(
                        c["min_saved_pct"]
                        for r in (x, y)
                        for c in r["blocks"]["incumbent" if key in old else "prior"][
                            "summary"
                        ].values()
                    ),
                    config=json.dumps(offer, sort_keys=True),
                )
            )
            if accepted:
                replacements.add(key)
                a[key], b[key], plan[key] = x, y, offer
        with (dest / "refinements.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(review[0]))
            writer.writeheader()
            writer.writerows(review)
        print("capped refinements", len(replacements), "/", len(challengers))
    stable_wins = set()
    if stable:
        assert capped
        frozen = {k: v for k, v in plan.items() if a[k]["passed"] and b[k]["passed"]}
        prev = dest / "stable_base.json"
        assert frozen == json.loads(prev.read_bytes())
        prev_sig = hashlib.sha256(prev.read_bytes()).hexdigest()
        offer = dest / "stable_plan.json"
        pool = json.loads(offer.read_bytes())
        assert pool and pool.keys() <= frozen.keys()
        sha = hashlib.sha256(offer.read_bytes()).hexdigest()
        parts = [
            evidence(
                dest / f"stable{i}.jsonl", arch, sha, logits_sig, (frozen, prev_sig)
            )
            for i in (0, 1)
        ]
        assert all(p.keys() == pool.keys() for p in parts)
        review = []
        for key, test in pool.items():
            assert test == dict(frozen[key], kernel="head_wmma", fast_cap=True)
            u, v = [p[key] for p in parts]
            assert u["spec"] == v["spec"] == dict(test, kernel="capped_wmma")
            assert u["prior"] == v["prior"] == prior.get(key)
            assert u["reverse"] != v["reverse"] and u["seed"] != v["seed"]
            assert not {u["seed"], v["seed"]} & {a[key]["seed"], b[key]["seed"], 713453}
            for r, original in zip((u, v), (a[key], b[key]), strict=True):
                assert all(
                    re.search(rf"pci_{fld}_id=(\d+)", r["device"])[1]
                    == re.search(rf"pci_{fld}_id=(\d+)", original["device"])[1]
                    for fld in ("domain", "bus", "device")
                )
            won = u["passed"] and v["passed"]
            margin = min(
                block["min_saved_pct"]
                for r in (u, v)
                for block in r["blocks"]["incumbent"]["summary"].values()
            )
            review.append(
                dict(
                    key=key,
                    accepted=int(won),
                    minimum_gain_pct=margin,
                    changed_top=sum(
                        r["stress_changed"] + r["changed_argmax_rows"] for r in (u, v)
                    ),
                    max_l2=max(r["stress_relative"] for r in (u, v)),
                    max_abs=max(r["epilogue_max_abs"] for r in (u, v)),
                )
            )
            if won:
                stable_wins.add(key)
                a[key], b[key], plan[key] = u, v, u["spec"]
        with (dest / "stable.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(review[0]))
            writer.writeheader()
            writer.writerows(review)
        print("Faster cap", len(stable_wins), "/", len(pool))
    if pressure:
        from .pressure_review import apply

        revised = apply(source, a, b, plan)
        if capped:
            prior = revised
            assert prior == json.loads(
                (base / "rdna_linear/logits_eager_routes.json").read_bytes()
            )
    selected = {}
    rows = []
    for key, (sid, m, n, k) in matrix.items():
        parts = a[key], b[key]
        one, two = parts
        assert one["seed"] != two["seed"] and one["reverse"] != two["reverse"]
        assert one["spec"] == two["spec"] == plan[key]
        if capped:
            assert one["prior"] == two["prior"] == prior.get(key)
        assert all(x["id"] == sid and x["seed"] not in screening_seeds for x in parts)
        passed = all(x["passed"] for x in parts)
        if passed:
            selected[key] = plan[key]
        row = dict(
            arch=arch,
            source=source,
            mode="eager",
            id=sid,
            m=m,
            n=n,
            k=k,
            stride=k,
            key=key,
            kernel=plan[key]["kernel"],
            output_dtype="float32",
            soft_cap=30,
            spec=json.dumps(plan[key], sort_keys=True, separators=(",", ":")),
            status="selected" if passed else "stock",
            run1="stable0"
            if key in stable_wins
            else "refine0"
            if key in replacements
            else "extra0"
            if key in extras
            else trials[0].stem,
            run2="stable1"
            if key in stable_wins
            else "refine1"
            if key in replacements
            else "extra1"
            if key in extras
            else trials[1].stem,
            rounds=min(x["rounds"] for x in parts),
            layers=1,
            rel_l2_stock=max(x["relative_l2"] for x in parts),
            rel_l2_fp32=max(x["sample_l2_fp32"] for x in parts),
            softcap_l2=max(x["softcap_l2"] for x in parts),
            changed_argmax_rows=sum(x["changed_argmax_rows"] for x in parts),
        )
        if "trial_name" in one:
            row.update(run1=one["trial_name"], run2=two["trial_name"])
        if capped:
            row.update(
                prior_kernel=prior.get(key, {"kernel": "stock"})["kernel"],
                epilogue_max_abs=max(x["epilogue_max_abs"] for x in parts),
                skip_gather=parts[0]["skip_gather"],
            )
        for tag, prefix in [("evicted", ""), ("repeated", "warm_")]:
            samples = [x["summary"][tag] for x in parts]
            control = mean(q["base_us"] for q in samples)
            candidate = mean(q["fly_us"] for q in samples)
            row.update(
                {
                    prefix + "control_us": control,
                    prefix + "candidate_us": candidate,
                    prefix + "min_saved_pct": min(q["min_saved_pct"] for q in samples),
                    prefix + "saved_pct": 100 * (1 - candidate / control),
                    prefix + "dispatch_us": candidate if passed else control,
                    prefix + "max_drift_pct": max(q["drift_pct"] for q in samples),
                    prefix + "min_wins": min(min(q["wins"]) for q in samples),
                }
            )
            for i, q in enumerate(samples):
                for field in [
                    "base_us",
                    "stock_repeat_us",
                    "fly_us",
                    "min_saved_pct",
                    "drift_pct",
                ]:
                    row[prefix + f"trial{i}_" + field] = q[field]
            if capped:
                checks = [x["blocks"]["prior"]["summary"][tag] for x in parts]
                old = mean(q["base_us"] for q in checks)
                fused = mean(q["fly_us"] for q in checks)
                row[prefix + "prior_us"] = old
                row[prefix + "prior_candidate_us"] = fused
                row[prefix + "prior_saved_pct"] = 100 * (1 - fused / old)
                row[prefix + "prior_min_saved_pct"] = min(
                    q["min_saved_pct"] for q in checks
                )
        rows.append(row)
    with (dest / "results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if save:
        out = base / "rdna_linear" / (source + "_eager_routes.json")
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
        tmp.replace(out)
    print(
        arch,
        len(selected),
        "/",
        len(rows),
        Counter(r["kernel"] for r in selected.values()),
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", nargs="+", choices=["gfx1151", "gfx1100", "gfx1201"])
    p.add_argument("--save", action="store_true")
    p.add_argument("--capped", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--stable", action="store_true")
    p.add_argument("--pressure", action="store_true")
    args = p.parse_args()
    if args.extra and not args.capped:
        p.error("--extra requires --capped")
    for arch in args.arch:
        publish(
            arch,
            args.save,
            capped=args.capped,
            extra=args.extra,
            refine=args.refine,
            stable=args.stable,
            pressure=args.pressure,
        )
