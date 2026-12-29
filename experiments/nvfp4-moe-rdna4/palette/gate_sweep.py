"""Search all surviving gate schedules with the checkpoint addresses held fixed."""

import json
import random

from common import measure, paired

import direct
from cases import ROOT, build, layouts, problem, routes, verify, whole
from palettes import prepare_gate_palette
from placements import run
from schedules import eligible


def choices(path, model):
    with path.open() as f:
        assert next(map(json.loads, f)).get("model", "Qwen4") == model
    return [(s["kind"], s["index"], tuple(s["tile"])) for s in eligible(path)]


def make_store(banks, case):
    return {
        "scale": [prepare_gate_palette(b[-2]) for b in banks],
        "expert": build(case, "expert"),
        "inline": None,
    }


def captured(model, case, native, storage, kind, tile):
    p = direct.Plan(tuple(tile), native.down)
    return whole(
        model,
        case,
        p,
        storage[kind.split("-")[0]],
        buffer=kind.endswith("-buffer"),
        projection="gate",
    )


def evaluate(label, args, source, oracle):
    compiled, *earlier = args.screens
    model, case, trace = problem(label, args.mib)
    x, banks, wt, ids, _, counts, seed = case
    assert model in ("Qwen4", "Qwen3.8")
    native, control, tuned = layouts(model, len(x))
    assert tuple(native) == control
    targets = routes(case, oracle)
    storage = make_store(banks, case)
    base = whole(model, case, source.Plan(*control), source=source)
    checks, _ = verify(base, case, targets)
    trials = choices(compiled, model)
    if earlier:
        (original,) = earlier
        with original.open() as stream:
            row = next(
                row
                for row in list(map(json.loads, stream))[1:]
                if row["label"] == label
            )
        rejected = [t for g in row["groups"] for t in g["runs"] if "failure" in t]
        assert rejected and all(t["tile"][1] == 2 for t in rejected)
        trials = [t for t in trials if t[2][1] == 2]
    random.Random(3439 + len(x)).shuffle(trials)
    results = []
    for first in range(0, len(trials), 24):
        keep = {}
        group = {"runs": []}
        for kind, idx, gate in trials[first : first + 24]:
            name = f"{kind}/{idx}"
            graph = captured(model, case, native, storage, kind, gate)
            trial = {"kind": kind, "index": idx, "tile": gate}
            try:
                # Changing the number of K16 groups per lane changes the sum.
                # Check the palette against *the same* inline schedule.
                raw = captured(model, case, native, storage, "inline", gate)
                trial["matched"], ref = verify(raw, case, targets)
                trial["checks"], _ = verify(graph, case, targets, against=ref)
                if not kind.startswith("scale") and any(
                    s["different"] for s in trial["checks"].values()
                ):
                    raise AssertionError("A power-of-two lookup changed the output")
            except AssertionError as exc:
                trial["failure"] = str(exc)[:340]
            else:
                keep[name] = graph
            finally:
                wt.copy_(targets["original"][0])
                ids.copy_(targets["original"][1])
            group["runs"].append(trial)
        graphs = {"control": base[0], **{k: v[0] for k, v in keep.items()}}
        us = measure(
            graphs, args.rounds, target_us=args.batch, copies=len(banks), warmup_us=8800
        )
        group["original"] = us["control"]
        for trial in group["runs"]:
            if "failure" in trial:
                continue
            name = f"{trial['kind']}/{trial['index']}"
            trial["us"] = us[name]
            trial["paired"] = paired(group["original"], us[name])
        print(
            label,
            first + len(group["runs"]),
            "of",
            len(trials),
            len(keep),
            "correct",
            flush=True,
        )
        results.append(group)
    return {
        "model": model,
        "label": label,
        "m": len(x),
        "bucket": tuned,
        "trace": trace,
        "seed": seed,
        "copies": len(banks),
        "counts": counts,
        "plan": native,
        "control": checks,
        "groups": results,
    }


if __name__ == "__main__":
    run(__doc__, __file__, evaluate, (ROOT / "schedules.py", ROOT / "instructions.py"))
