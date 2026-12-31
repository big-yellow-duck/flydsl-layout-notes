"""Match every HC route against five marked GFX kernel traces and hardware counters."""

import argparse, csv, json
from pathlib import Path
from statistics import median
from lab1151.summarize_pmc import profile_samples
from .plans import route_key, parse

SYMBOLS = {
    "wmma": "_hc_gated_wmma",
    "dot": "_hc_up_mix_dot",
    "split": "_hc_split_wmma",
    "subwave": "_hc_up_subwave",
}


def decode(tag):
    mode, m, pitch, method, step = tag.split("_")
    assert mode in ("hgraph", "heager") and method in ("stock", "independent", "worker")
    return (mode[1:], int(m), int(pitch), method), int(step)


def geometry(m, s):
    if s["kernel"] == "wmma":
        threads = s["waves_m"] * s["waves_n"] * 32
        groups = ((m + s["tile_m"] - 1) // s["tile_m"]) * (2048 // s["channels"])
    elif s["kernel"] == "subwave":
        threads = s["waves"] * 32
        groups = 2048 // (s["waves"] * (32 // s["lanes"]))
    elif s["kernel"] == "split":
        threads = s["waves_k"] * 32
        groups = ((m + s["tile_m"] - 1) // s["tile_m"]) * 128
    else:
        assert s["kernel"] == "dot"
        threads = s["waves"] * 32
        groups = 2048 // (s["waves"] * s["cols"] * (32 // s["lanes"]))
    return threads, groups * threads


def verify(folder, arch, tables, prefix="gemm"):
    groups, invalid, per = profile_samples(
        folder.resolve(), decode, prefix=prefix, complete=True
    )
    assert groups and not invalid, (folder, len(invalid), list(invalid)[:4])
    expected = {}
    for mode, table in tables.items():
        for key, s in table.items():
            target, m, pitch = parse(key)
            assert target == arch
            for method in ("stock", "independent", "worker"):
                expected[mode, m, pitch, method] = s
    assert set(expected) == set(per), (
        set(expected) - set(per),
        set(per) - set(expected),
    )
    for (mode, m, pitch, method), spec in sorted(expected.items()):
        key = route_key(arch, m, pitch)
        samples = per[mode, m, pitch, method]
        assert set(samples) == set(range(5))
        traces = list(samples.values())
        signatures = {
            tuple(
                sorted(
                    (r["symbol"], r["Workgroup_Size"], r["Grid_Size"]) for r in trace
                )
            )
            for trace in traces
        }
        assert len(signatures) == 1, (key, signatures)
        for trace in traces:
            hits = [r for r in trace if r["symbol"].startswith(tuple(SYMBOLS.values()))]
            if method == "worker":
                assert len(hits) == 1 and len(trace) == (1 if spec["silu"] else 2), (
                    key,
                    trace,
                )
                r = hits[0]
                assert r["symbol"].startswith(SYMBOLS[spec["kernel"]]), (key, r)
                assert r["Scratch_Size"] == 0, (key, r["Scratch_Size"])
                assert (r["Workgroup_Size"], r["Grid_Size"]) == geometry(m, spec), (
                    key,
                    r,
                    spec,
                )
            else:
                assert not hits
                if arch != "gfx1151" or m not in (1, 2, 4):
                    assert len(trace) >= 3, (key, trace)
        record = dict(
            key=key,
            mode=mode,
            method=method,
            kernel=spec["kernel"],
            fused_silu=spec["silu"],
            replays=len(traces),
            dispatches=len(traces[0]),
            symbols=" / ".join(r["symbol"] for r in traces[0]),
        )
        for label in (
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Block_Size",
            "VGPR_Count",
            "Scratch_Size",
            "SQ_WAVES_sum",
            "SQ_INSTS_ALL_sum",
            "FETCH_SIZE",
        ):
            if not all(label in r for trace in traces for r in trace):
                if label in ("FETCH_SIZE", "SQ_INSTS_ALL_sum"):
                    record[label] = None
                    continue
                raise ValueError(f"Missing required counter {label}")
            fn = (
                max
                if label
                in ("Workgroup_Size", "LDS_Block_Size", "VGPR_Count", "Scratch_Size")
                else sum
            )
            record[label] = median(fn(r[label] for r in trace) for trace in traces)
        yield record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("arch")
    p.add_argument("--prefix", default="gemm")
    p.add_argument("--trial", type=Path)
    p.add_argument("--tables", type=Path)
    a = p.parse_args()
    tables = {}
    if a.trial:
        tables = dict.fromkeys(("graph", "eager"), json.loads(a.trial.read_bytes()))
    else:
        d = (
            a.tables
            or Path(__file__).resolve().parents[1]
            / ("lab" + a.arch[3:])
            / "rdna_linear"
        )
        for mode, path in (
            ("graph", d / "hc_routes.json"),
            ("eager", d / "hc_eager_routes.json"),
        ):
            if path.is_file():
                tables[mode] = json.loads(path.read_bytes())
    rows = list(verify(a.folder, a.arch, tables, a.prefix))
    assert rows
    with (a.folder / "hc_by_shape.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        a.arch,
        len(rows) // 3,
        "routes",
        sum(r["dispatches"] * r["replays"] for r in rows),
        "dispatches",
    )


if __name__ == "__main__":
    main()
