"""Evaluate additional gfx1151 kernels after the priority screen.

Fresh trials may nominate a different candidate. In a confirmation the first
configuration is the sole nominee. An optional second entry is an existing
graph winner which the nominee must also beat, in both reuse regimes.
A replacement that loses on actual Qwen4 weights leaves its predecessor intact.
"""

from collections import defaultdict
from pathlib import Path
import argparse, json
from plans import root, runs, rows, dump
from prepare import dims, indices, shapes
from rank import prior
from review import data, publish, raw_stats
from real_roles import roles

callers = {"vllm": "v", "torch": "f"}
sources = {"vllm": "vllm", "torch": "functional"}


def fname(caller, mode):
    return (
        ("" if caller == "vllm" else "functional_")
        + ("eager_" if mode == "eager" else "")
        + "routes.json"
    )


def old(prefix, caller, mode):
    path = runs / (prefix + "_before") / fname(caller, mode)
    return json.loads(path.read_text()) if path.exists() else {}


def collect(args):
    prefix = args.name
    publish(args.base, runs / (prefix + "_before"), False)
    for caller, letter in callers.items():
        initial = "p0trial" if caller == "vllm" else "p0function"
        known = {r["route"] for r in rows([initial])}
        incumbent = old(prefix, caller, "graph")
        plans = defaultdict(list)
        for tag in args.tags:
            evidence = list(rows([tag]))
            assert evidence
            for r in evidence:
                key = r["route"]
                if key not in known:
                    continue
                controls = {}
                choices = []
                for v in r["results"]:
                    cfg = v["spec"]
                    if isinstance(cfg, str):
                        if cfg == ("vllm" if caller == "vllm" else "torch"):
                            controls[v["group"]] = v["us"]
                        continue
                    assert v["rel_l2"] < 0.003
                    ratio = v["us"] / controls[v["group"]]
                    if (
                        cfg == incumbent.get(key)
                        or cfg == prior.get(key)
                        or ratio > 1.035
                    ):
                        continue
                    choices.append((ratio, cfg))
                for _, cfg in sorted(choices, key=lambda t: t[0])[:3]:
                    if cfg not in plans[key]:
                        plans[key].append(cfg)
        # Include the nominees from the real 80-layer HC-down rotations.
        # They must independently pass the same stock and incumbent races.
        if caller == "vllm" and (runs / "graphs_only").exists():
            for study in ("low_pass", "short_pass", "width_pass", "width_ordinary"):
                nominees = json.loads(
                    (root / "hc_down_lab" / (study + ".json")).read_bytes()
                )
                for key, options in nominees.items():
                    assert key in known and key.endswith("/272/8192/8256")
                    for spec in options:
                        if (
                            spec not in (incumbent.get(key), prior.get(key))
                            and spec not in plans[key]
                        ):
                            plans[key].append(spec)
        for key, value in plans.items():
            if key in incumbent:
                value.append(incumbent[key])
        dump(prefix + letter + "pool", dict(plans))


def nominate(args):
    prefix = args.name
    groups = []
    for caller, letter in callers.items():
        incumbent = old(prefix, caller, "graph")
        active = old(prefix, caller, "eager")
        graph = {}
        eager = {}
        pool = data(prefix + letter + "pool")
        if not pool:
            continue
        seen = set()
        for r in rows([prefix + letter + "trial"]):
            key = r["route"]
            assert key not in seen and r["specs"][0] == caller and r["duplicate"]
            seen.add(key)
            old_cfg = incumbent.get(key)
            choices = []
            for spec in pool[key]:
                if spec == old_cfg:
                    continue
                trial = raw_stats(r, spec, caller, old_cfg)
                cold = trial["saved_pct"]
                hot = trial["warm_saved_pct"]
                score = 0.8 * cold + 0.2 * min(hot, 20)
                under = min(
                    cold,
                    hot,
                    trial.get("incumbent_saved_pct", 100),
                    trial.get("warm_incumbent_saved_pct", 100),
                )
                choices.append(((trial["pass_gate"], under > 0.5, score), spec, under))
            if not choices:
                continue
            quality, spec, margin = max(choices, key=lambda t: t[0])
            if quality[0] or margin > 0.25:
                graph[key] = [spec, old_cfg] if old_cfg else [spec]
            if (
                key not in active
                and shapes[r["id"]]["kind"] != "head"
                and quality[2] > 1.0
            ):
                eager[key] = spec
        assert seen == pool.keys()
        if (runs / "graphs_only").exists():
            eager.clear()
        for mode, entries in [("graph", graph), ("eager", eager)]:
            tag = prefix + letter + mode[0]
            dump(tag, entries)
            if entries:
                groups.append(
                    dict(
                        plan=tag,
                        mode=mode,
                        caller=caller,
                        runs=[tag + "_a", tag + "_b"],
                        refine=True,
                    )
                )
    manifest = json.loads(args.base.read_text())
    manifest["groups"].extend(groups)
    dump_file(runs / (prefix + "_groups.json"), groups)
    dump_file(runs / (prefix + "_with.json"), manifest)


def dump_file(path, o):
    path.write_text(json.dumps(o, indent=2, sort_keys=True) + "\n")


def rotation(args):
    prefix = args.name
    groups = data(prefix + "_groups")
    dest = runs / (prefix + "_review")
    checked = publish(runs / (prefix + "_with.json"), dest, False)
    added = {g["runs"][0] for g in groups}
    path = runs / (prefix + "_weights")
    path.mkdir(exist_ok=True)
    for mode in ("graph", "eager"):
        candidates = {
            r["key"]: json.loads(r["spec"])
            for r in checked
            if r["source"] == "vllm"
            and r["mode"] == mode
            and r["run1"] in added
            and r["status"] == "selected"
            and r["id"] in roles
            and roles[r["id"]][:3] == (r["n"], r["k"], r["stride"])
        }
        print("check rotations", mode, len(candidates))
        dump_file(path / fname("vllm", mode), candidates)


def merge(args):
    prefix = args.name
    groups = data(prefix + "_groups")
    baseline = json.loads(args.base.read_text())
    pending = {
        (mode, k): v
        for mode in ("graph", "eager")
        for k, v in json.loads(
            (runs / (prefix + "_weights") / fname("vllm", mode)).read_bytes()
        ).items()
    }
    for r in rows([prefix + "stack"]):
        sig = r["mode"], r["key"]
        assert pending.pop(sig) == r["spec"]
        if not r["passed"]:
            (group,) = [
                g for g in groups if g["caller"] == "vllm" and g["mode"] == r["mode"]
            ]
            group.setdefault("reject", []).append(r["key"])
    assert not pending
    assert not {g["plan"] for g in groups} & {g["plan"] for g in baseline["groups"]}
    baseline["groups"].extend(groups)
    dump_file(args.dest, baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["collect", "nominate", "rotation", "merge"])
    p.add_argument("--name", default="r")
    p.add_argument(
        "--base",
        type=Path,
        default=root
        / (
            "priority_events.json"
            if (runs / "graphs_only").exists()
            else "priority_extra.json"
        ),
    )
    p.add_argument("--dest", type=Path, default=root / "improved.json")
    p.add_argument("--tags", nargs="+", default=["pipe", "spread", "stripe"])
    opt = p.parse_args()
    {"collect": collect, "nominate": nominate, "rotation": rotation, "merge": merge}[
        opt.step
    ](opt)
