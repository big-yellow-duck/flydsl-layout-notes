"""Rebuild and audit the gfx1151 deployment from paired independent confirmations."""

import argparse, csv, json, hashlib, statistics as stats
from collections import Counter
from pathlib import Path
from plans import root, runs, rows
from prepare import shapes, dims, indices
from rank import assess, prior, compare

sources = {"vllm": "vllm", "torch": "functional", "mm": "mm"}


def data(tag):
    return json.loads((runs / (tag + ".json")).read_text())


def raw_stats(r, spec, caller, against=None):
    i = r["specs"].index(spec)
    a = assess(r, i, caller)
    own = r["errors"][i]
    incumbent = {}
    if against is not None:
        assert against != spec
        j = r["specs"].index(against)
        incumbent["against"] = json.dumps(
            against, sort_keys=True, separators=(",", ":")
        )
        for mode, prefix in [("stream", ""), ("warm", "warm_")]:
            direct = compare(r, i, j, mode)
            incumbent[prefix + "incumbent_us"] = direct["reference_us"]
            incumbent[prefix + "incumbent_saved_pct"] = direct["saved"] * 100
            a["passed"] &= (
                min(direct["paired"], direct["saved"])
                >= max(0.02, 2 * a[mode]["drift"])
                and min(direct["order1"], direct["order2"]) > 0
                and direct["wins"] >= 0.75 * direct["rounds"]
            )
    if caller == "vllm" and r["route"] in prior:
        old = prior[r["route"]]
        j = r["specs"].index(old)
        cmp = compare(r, i, j, "stream") if i != j else None
        incumbent.update(
            prior_us=stats.median(r["stream"][j]),
            prior_saved_pct=cmp["saved"] * 100 if cmp else 0.0,
        )
    q = a["stream"]
    hot = a["warm"]
    return dict(
        pass_gate=a["passed"],
        rounds=r["rounds"],
        layers=r["count"],
        control_us=q["reference_us"],
        candidate_us=q["candidate_us"],
        saved_pct=q["saved"] * 100,
        warm_control_us=hot["reference_us"],
        warm_candidate_us=hot["candidate_us"],
        warm_saved_pct=hot["saved"] * 100,
        drift_pct=max(q["drift"], hot["drift"]) * 100,
        min_wins=min(q["wins"], hot["wins"]),
        rel_l2_fp32=own[0],
        rel_l2_stock=own[1],
        **incumbent,
    )


def eager_stats(r):
    q = r["summary"]["evicted"]
    hot = r["summary"]["repeated"]
    return dict(
        pass_gate=bool(
            r["candidate"] and r["relative_l2"] < 0.006 and r["sample_l2_fp32"] < 0.003
        ),
        rounds=r["rounds"],
        layers=1,
        control_us=q["base_us"],
        candidate_us=q["fly_us"],
        saved_pct=100 * (1 - q["fly_us"] / q["base_us"]),
        warm_control_us=hot["base_us"],
        warm_candidate_us=hot["fly_us"],
        warm_saved_pct=100 * (1 - hot["fly_us"] / hot["base_us"]),
        drift_pct=max(q["drift_pct"], hot["drift_pct"]),
        min_wins=min(q["wins"] + hot["wins"]),
        rel_l2_stock=r["relative_l2"],
        rel_l2_fp32=r["sample_l2_fp32"],
        **(
            {
                "changed_argmax_rows": r["changed_argmax_rows"],
            }
            if "changed_argmax_rows" in r
            else {}
        ),
    )


def pair(group):
    plan = group["plan"]
    one, two = group["runs"]
    mode = group.get("mode", "graph")
    caller = group.get("caller", "vllm")
    source = sources[caller]
    configs = data(plan)
    if mode == "graph":
        metas = [data(tag) for tag in (one, two)]
        assert metas[0]["seed"] != metas[1]["seed"]
        assert metas[0].get("clock") == metas[1].get("clock")
        h = hashlib.sha256((runs / (plan + ".json")).read_bytes()).hexdigest()
        for meta in metas:
            assert (
                meta["plan_hash"] == h
                and meta["duplicate"]
                and (caller != "vllm" or meta["prior"])
                and meta.get("caller", "vllm") == caller
            )
    blocks = []
    for run in (one, two):
        d = {}
        for r in rows([run]):
            key = r["route"] if mode == "graph" else r["key"]
            assert key not in d
            d[key] = r
        blocks.append(d)
    assert set(blocks[0]) == set(blocks[1]) == set(configs), (
        one,
        two,
        len(blocks[0]),
        len(blocks[1]),
        len(configs),
    )
    for key, cfg in configs.items():
        m, n, k, s = dims(key)
        sid = indices[n, k]
        spec = cfg
        against = None
        if isinstance(cfg, list):
            if len(cfg) == 2:
                assert group.get("refine") and mode == "graph"
                against = cfg[1]
            else:
                assert len(cfg) == 1
            spec = cfg[0]
        a, b = [block[key] for block in blocks]
        assert a["id"] == b["id"] == sid
        if mode == "graph":
            assert a["specs"][0] == b["specs"][0] == caller
            assert a.get("clock") == b.get("clock") == metas[0].get("clock")
            results = [raw_stats(r, spec, caller, against) for r in (a, b)]
        elif mode == "eager":
            assert a["seed"] != b["seed"]
            for r in (a, b):
                assert r.get("caller", "vllm") == caller
                assert (
                    r["eviction"] == "read"
                    and r["spec"] == spec
                    and r["rounds"] % 6 == 0
                )
            results = [eager_stats(r) for r in (a, b)]
        else:
            raise ValueError(mode)
        passed = all(q["pass_gate"] for q in results)
        row = dict(
            arch="gfx1151",
            id=sid,
            m=m,
            n=n,
            k=k,
            stride=s,
            kind=shapes[sid]["kind"],
            source=source,
            mode=mode,
            key=key,
            status="selected" if passed else "stock",
            kernel=spec["kernel"],
            spec=json.dumps(spec, sort_keys=True, separators=(",", ":")),
            clock=a.get("clock", "synchronized_replay" if mode == "graph" else "host"),
            run1=one,
            run2=two,
            pass1=results[0]["pass_gate"],
            pass2=results[1]["pass_gate"],
        )
        for name in results[0]:
            if name == "pass_gate":
                continue
            vals = [q[name] for q in results]
            if name == "against":
                assert vals[0] == vals[1]
                row[name] = vals[0]
                continue
            method = (
                max
                if name in ("drift_pct", "rel_l2_fp32", "rel_l2_stock")
                else sum
                if name == "changed_argmax_rows"
                else min
                if name in ("rounds", "min_wins", "layers")
                else stats.mean
            )
            row[name] = round(method(vals), 7)
        for mode2 in ("", "warm_"):
            row[mode2 + "min_saved_pct"] = round(
                min(q[mode2 + "saved_pct"] for q in results), 4
            )
        row["dispatch_us"] = row["candidate_us"] if passed else row["control_us"]
        row["candidate_tflops"] = round(2 * m * n * k / (1e6 * row["candidate_us"]), 3)
        row["weight_gbs"] = round(2 * n * k / (1e3 * row["candidate_us"]), 3)
        yield row


def write_csv(file, entries):
    fields = list(dict.fromkeys(col for r in entries for col in r))
    with file.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(entries)


def publish(manifest, dest, save):
    groups = json.loads(Path(manifest).read_text())
    unique = {}
    tables = {(s, m): {} for s in sources.values() for m in ("graph", "eager")}
    veto = set(tuple(x) for x in groups.get("exclude", []))
    for group in groups["groups"]:
        if group.get("refresh"):
            from refine_heads import approved

            current = {
                key: r
                for (src, mode, key), r in unique.items()
                if src == "vllm" and mode == "eager" and r["kind"] == "head"
            }
            eligible = approved(current)
        if group.get("challenge"):
            from head_compare import preferred

            replace = preferred()
        for row in pair(group):
            sig = (row["source"], row["mode"], row["key"])
            if group.get("refresh"):
                assert sig[:2] == ("vllm", "eager") and sig in unique
                if row["key"] not in eligible:
                    continue
                assert (
                    row["status"] == "selected" and row["spec"] == eligible[row["key"]]
                )
            elif group.get("refine"):
                # Each replacement beats both controls and any current winner
                # in the frozen run. Keep the prior entry after a failed
                # real-weight rotation rather than losing a good route.
                if row["key"] in group.get("reject", ()):
                    continue
                if sig in unique and row["status"] != "selected":
                    continue
                if sig in unique and unique[sig]["status"] == "selected":
                    assert row.get("against") == unique[sig]["spec"], sig
            elif sig in unique:
                assert group.get("challenge") and sig[:2] == ("vllm", "eager"), sig
                if row["status"] != "selected":
                    continue
                if unique[sig]["status"] == "selected" and row["key"] not in replace:
                    continue
            if sig in veto:
                row["status"] = "vetoed"
                row["dispatch_us"] = row["control_us"]
            unique[sig] = row
    for sig, row in unique.items():
        if row["status"] == "selected":
            tables[sig[:2]][sig[2]] = json.loads(row["spec"])
    assert veto <= set(unique)
    entries = sorted(
        unique.values(),
        key=lambda r: (r["id"], r["stride"], r["m"], r["source"], r["mode"]),
    )
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "results.csv", entries)
    print("reviewed", len(entries), "status", Counter(e["status"] for e in entries))
    for (source, mode), table in tables.items():
        fname = (
            ("" if source == "vllm" else source + "_")
            + ("eager_" if mode == "eager" else "")
            + "routes.json"
        )
        if (
            not table
            and source != "vllm"
            and mode == "eager"
            and not (root / "rdna_linear" / fname).exists()
        ):
            continue
        content = json.dumps(table, sort_keys=True, indent=2) + "\n"
        (dest / fname).write_text(content)
        if save:
            out = root / "rdna_linear" / fname
            tmp = out.with_suffix(".tmp")
            tmp.write_text(content)
            tmp.replace(out)
        print(fname, len(table), Counter(c["kernel"] for c in table.values()))
    return entries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--save", action="store_true")
    p.add_argument("--dest", type=Path, default=runs / "reviewed")
    args = p.parse_args()
    publish(args.manifest, args.dest, args.save)
