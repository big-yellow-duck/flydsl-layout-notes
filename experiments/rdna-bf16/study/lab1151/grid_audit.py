"""Cross-check scheduler descriptors, HIP graph membership and table selections."""

import argparse, ast, csv, json
from pathlib import Path
from model_report import shared_counts, runs, dump, trace, hc_counts


def read(tag):
    path = runs / tag
    decisions = json.loads((path / "decisions.json").read_text())
    by = {}
    path_csv = runs / f"{tag}.csv"
    if not path_csv.is_file():
        dump(path_csv, [dict(run=tag, **row) for row in trace(path)])
    with path_csv.open() as f:
        for r in csv.DictReader(f):
            label = r["tag"]
            d, *rest = decisions[label]
            assert len(rest) + 1 == int(r["steps"]) and all(x == d for x in rest)
            calls = int(r["graph_calls"])
            assert (
                (d["mode"] == "FULL" and calls == 1)
                or (d["mode"] == "PIECEWISE" and calls > 1)
                or (d["mode"] == "NONE" and calls == 0)
            ), (tag, label, d, calls)
            assert d["rows"] >= d["scheduled"]
            assert int(r["in_graph"]) > 0 if calls else int(r["in_graph"]) == 0
            assert label not in by
            by[label] = (d, r)
    assert by.keys() == decisions.keys()
    return by


def compare(control, selector):
    before = read(control)
    after = read(selector)
    assert before.keys() == after.keys()
    folder = runs / selector
    heads = json.loads((folder / "head_rows.json").read_text())
    state = json.loads((folder / "dispatch_done.json").read_text())[0]
    warm = json.loads((folder / "dispatch_loaded.json").read_text())[0]
    assert all(
        not v["missed"] and v["captured"] == warm[k]["captured"]
        for k, v in state.items()
    )
    assert state["vllm"]["captured"]
    for label, (d, r) in after.items():
        ref, b = before[label]
        assert d == ref and b["graph_calls"] == r["graph_calls"]
        phase, suffix = label.split("_", 1)
        assert phase != "decode" or d["mode"] == "FULL"
        nr = d["rows"]
        replay = d["mode"] != "NONE"

        def expected(family, cols, count):
            return (
                count
                if replay
                and any(
                    x[:2] == [nr, cols]
                    for x in state.get(family + "_pair", {}).get("captured", [])
                )
                else 0
            )

        gdn = expected("gdn", 12288, 30)
        qsa = expected("qsa", 9216, 10)
        matched = ast.literal_eval(r["graph_families"]).get("gdn_pair", 0)
        assert (gdn + qsa) * int(r["steps"]) == matched, (label, nr, gdn, qsa, matched)
        assert not ast.literal_eval(r["outside_families"]).get("gdn_pair")
        a = json.loads((runs / control / f"{suffix}.json").read_text())
        z = json.loads((folder / f"{suffix}.json").read_text())
        submitted = int(suffix.split("_", 1)[0][1:])
        assert d["requests"] <= submitted == len(a) == len(z) and all(
            len(x) == 18 for x in a + z
        )
        calls = heads.get(label, [])
        assert len(calls) == int(r["steps"]) and all(
            row == calls[0] for row in calls
        ), (label, calls)
        head = calls[0]
        assert not head["capturing"] and head["m"] > 0
        if phase == "decode":
            assert int(r["new_outside"]) >= int(head["selected"])

        hc_inside, hc_outside = hc_counts(r, state, nr)
        yield dict(
            region=label,
            hc_inside=hc_inside,
            hc_outside=hc_outside,
            **shared_counts(r, state, nr),
            submitted=submitted,
            head_m=head["m"],
            head_pitch=head["pitch"],
            head_selected=head["selected"],
            **d,
            graph_calls=r["graph_calls"],
            stock_kernels=b["all_kernels"],
            worker_kernels=r["all_kernels"],
            in_graph=r["in_graph"],
            custom_inside=r["new_in_graph"],
            custom_outside=r["new_outside"],
            gdn_paired=gdn,
            qsa_paired=qsa,
            first_matching=sum(x[0] == y[0] for x, y in zip(a, z))
            if phase == "decode"
            else "",
            all_matching=sum(x == y for x, y in zip(a, z)) if phase == "decode" else "",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock")
    p.add_argument("worker", nargs="?")
    p.add_argument("-o", type=Path, default=runs / "graph_grid.csv")
    a = p.parse_args()
    if a.worker:
        data = list(compare(a.stock, a.worker))
        dump(a.o, data)
        print(
            len(data),
            "regions verified",
            sum(x["gdn_paired"] + x["qsa_paired"] for x in data),
            "combined calls per first replay of all regions",
        )
    else:
        evidence = read(a.stock)
        print(
            len(evidence),
            "regions",
            sorted({(d["mode"], d["rows"]) for d, _ in evidence.values()}),
        )
