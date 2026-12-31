"""Join model traces with actual prewarm state and token agreement."""

import argparse, ast, csv, json
from pathlib import Path

from model_report import shared_counts, dump, runs, hc_counts, trace


def traces(tag):
    path = runs / (tag + ".csv")
    if not path.is_file():
        dump(path, [dict(run=tag, **r) for r in trace(runs / tag)])
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14 and {r["run"] for r in rows} == {tag}
    return {r["tag"]: r for r in rows}


def compare(base, other):
    controls = traces(base)
    result = traces(other)
    assert controls.keys() == result.keys()
    folder = runs / other
    state = {}
    if (folder / "dispatch_done.json").is_file():
        state = json.loads((folder / "dispatch_done.json").read_text())[0]
        warm = json.loads((folder / "dispatch_loaded.json").read_text())[0]
        assert all(not v["missed"] for v in state.values())
        assert all(v["captured"] == warm[k]["captured"] for k, v in state.items())
        assert state["vllm"]["captured"]
    for tag, row in result.items():
        orig = controls[tag]
        phase, label = tag.split("_", 1)
        batch, size = map(int, (f[1:] for f in label.split("_")))
        steps = int(row["steps"])
        launches = int(row["graph_calls"])
        assert launches == int(orig["graph_calls"])
        if phase == "decode":
            assert steps == 5 and launches == 1
        else:
            assert steps == 1 and (launches > 1 if size == 16 else launches == 0)
        m = batch if phase == "decode" else batch * size
        expected = 0
        for family, n, count in (("gdn_pair", 12288, 30), ("qsa_pair", 9216, 10)):
            active = {tuple(s[:2]) for s in state.get(family, {}).get("captured", ())}
            if launches and (m, n) in active:
                expected += count
        actual = ast.literal_eval(row["graph_families"]).get("gdn_pair", 0)
        assert actual == expected * steps, (other, tag, actual, expected, steps)
        assert ast.literal_eval(row["outside_families"]).get("gdn_pair", 0) == 0
        hc_inside, hc_outside = hc_counts(row, state, m)
        before = json.loads((runs / base / (label + ".json")).read_text())
        after = json.loads((folder / (label + ".json")).read_text())
        assert len(before) == len(after) == batch
        assert all(len(q) == 18 for q in before + after)
        yield dict(
            run=other,
            region=tag,
            mode="full" if launches == 1 else "piecewise" if launches else "eager",
            graph_calls=launches,
            measurements=steps,
            kernels_before=int(orig["all_kernels"]),
            kernels_after=int(row["all_kernels"]),
            fly_inside=int(row["new_in_graph"]),
            fly_outside=int(row["new_outside"]),
            pairs_per_step=expected,
            hc_inside=hc_inside,
            hc_outside=hc_outside,
            **shared_counts(row, state, m),
            first_match=sum(q[0] == r[0] for q, r in zip(before, after))
            if phase == "decode"
            else "",
            sequence_match=sum(q == r for q, r in zip(before, after))
            if phase == "decode"
            else "",
            sequences=batch if phase == "decode" else "",
        )


def main(tags, output):
    rows = []
    for name in tags:
        group = list(compare("model_stock", name))
        dec = [r for r in group if r["mode"] == "full"]
        print(
            name,
            "pairs",
            sum(r["pairs_per_step"] * r["measurements"] for r in group),
            "first/whole/total",
            [
                sum(r[key] for r in dec)
                for key in ["first_match", "sequence_match", "sequences"]
            ],
        )
        rows.extend(group)
    dump(output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("-o", type=Path, default=runs / "model_comparison.csv")
    a = p.parse_args()
    main(a.tags, a.o)
