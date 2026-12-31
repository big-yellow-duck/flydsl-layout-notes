"""Freeze the remaining gfx1151 schedules without looking at their confirmations."""

import argparse, csv, json, collections
from plans import rows, root, runs, dump
from prepare import shapes, source as site
from rank import ink, mm

sources = {"vllm": "v", "torch": "f", "mm": "m"}
discovery = ["p0", "p0large", "dense", "compact", "heads", "long", "longhead"]


def reviewed():
    # A rejected refinement with no incumbent does not count as a
    # measured fallback. Include it in the fresh full-grid confirmations.
    with (runs / "r_checked" / "results.csv").open() as f:
        return list(csv.DictReader(f))


def tested(evidence, mode):
    by_caller = collections.defaultdict(set)
    for r in evidence:
        if r["mode"] == mode:
            by_caller["torch" if r["source"] == "functional" else r["source"]].add(
                r["key"]
            )
    return by_caller


def screen(caller, omitted):
    answer = {}
    for r in rows(discovery):
        key = r["route"]
        if key in omitted:
            continue
        if (site(key) == "mm") != (caller == "mm"):
            continue
        if caller == "torch" and r["id"] not in ink:
            continue
        assert key not in answer
        options = []
        reference = None
        for v in r["results"]:
            if isinstance(v["spec"], str):
                if v["spec"] == ("vllm" if caller == "vllm" else "torch"):
                    reference = v["us"]
                continue
            assert v["rel_l2"] < 0.003 and reference > 0
            options.append((1 - v["us"] / reference, v["spec"]))
        gain, spec = max(options, key=lambda q: q[0])
        answer[key] = dict(gain=gain, spec=spec, id=r["id"], m=r["m"])
    # Supplemental grids use independent within-packet controls. Nominating
    # one from them here keeps both subsequent validation runs blinded.
    for tag in (
        "pipe",
        "spread",
        "stripe",
        "cross",
        "oblong",
        "addons",
        "ahead",
        "transfer",
        "hc_tiles",
        "hc_long",
        "quadrant",
        "quad_more",
        "quad_order",
        "vector",
        "vector_plus",
        "head_band",
        "special",
        "special_late",
        "panel_mix",
        "panel_transfer",
        "wave_transfer",
        "strip_try",
        "strip_low",
        "canonical",
    ):
        if not (runs / (tag + ".jsonl")).is_file():
            continue
        if tag in {
            "panel_mix",
            "panel_transfer",
            "wave_transfer",
            "strip_try",
            "strip_low",
            "canonical",
        }:
            expected = set(json.loads((runs / (tag + "_grid.json")).read_bytes()))
            observed = [r["route"] for r in rows([tag])]
            assert len(observed) == len(expected) and set(observed) == expected, tag
        changed = set()
        for r in rows([tag]):
            key = r["route"]
            if key not in answer:
                continue
            method = "vllm" if caller == "vllm" else "torch"
            control = {v["group"]: v["us"] for v in r["results"] if v["spec"] == method}
            for v in r["results"]:
                if isinstance(v["spec"], str):
                    continue
                assert v["rel_l2"] < 0.003
                gain = 1 - v["us"] / control[v["group"]]
                if gain > answer[key]["gain"]:
                    answer[key].update(gain=gain, spec=v["spec"])
                    changed.add(key)
        if changed:
            print(caller, tag, "nominees improved", len(changed))
    assert not omitted & answer.keys()
    return answer


def group(key, sid, m):
    if sid in ink | mm:
        return "i"
    if m <= 128:
        return "s"
    return "h" if shapes[sid]["kind"] == "head" else "l"


def create():
    # Include every unconfirmed geometry, even where the initial screen lost.
    # Only the discovery race chooses this nominee. The confirmation pair
    # stays independent of every earlier round.
    old = tested(reviewed(), "graph")
    summary = {}
    sizes = {}
    for caller, code in sources.items():
        dataset = screen(caller, old[caller])
        sizes[caller] = len(dataset) + len(old[caller])
        batches = collections.defaultdict(dict)
        for key, r in dataset.items():
            sid = r["id"]
            m = r["m"]
            g = group(key, sid, m)
            batches["b" + code + g][key] = [r["spec"]]
        for name, plan in batches.items():
            dump(name, plan)
            summary[name] = dict(
                plan=name, runs=[name + "_a", name + "_b"], caller=caller, mode="graph"
            )
    assert sizes == {"vllm": 3680, "torch": 680, "mm": 120}, sizes
    (runs / "broad_plans.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(sizes)


def eager():
    from review import pair

    summary = json.loads((runs / "broad_plans.json").read_text())
    primary = json.loads((root / "improved.json").read_bytes())
    evidence = reviewed()
    old = tested(evidence, "eager")
    groups = collections.defaultdict(dict)
    graph = [r for r in evidence if r["mode"] == "graph"]
    for meta in summary.values():
        graph.extend(pair(meta))
    assert len(graph) == 4480
    scope = collections.Counter()
    for r in graph:
        # An eager call may prefer a candidate that narrowly lost on a
        # captured graph. Confirm it independently in the registered worker.
        tag = r["key"]
        source = r["source"]
        m = int(r["m"])
        caller = "torch" if source == "functional" else source
        if r["kind"] == "head" and m > 512:
            continue
        scope[caller] += 1
        if tag in old[caller]:
            continue
        if source == "functional":
            suffix = "f"
        elif source == "mm":
            suffix = "m"
        elif r["kind"] == "head":
            suffix = "h"
        else:
            suffix = "v"
        assert tag not in groups["be" + suffix]
        groups["be" + suffix][tag] = json.loads(r["spec"])
    assert scope == {"vllm": 3518, "torch": 656, "mm": 120}, scope
    print("independent eager grid", dict(scope))
    for name, plan in groups.items():
        caller = {"f": "torch", "m": "mm"}.get(name[-1], "vllm")
        dump(name, plan)
        summary[name] = dict(
            plan=name, runs=[name + "_a", name + "_b"], caller=caller, mode="eager"
        )
    primary["groups"].extend(summary.values())
    (root / "final.json").write_text(json.dumps(primary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("graph", "eager", "join"))
    a = p.parse_args()
    if a.stage == "graph":
        create()
    elif a.stage == "join":
        primary = json.loads((root / "improved.json").read_bytes())
        primary["groups"].extend(
            json.loads((runs / "broad_plans.json").read_bytes()).values()
        )
        (root / "final.json").write_text(json.dumps(primary, indent=2) + "\n")
    else:
        eager()
