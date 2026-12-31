"""Validate the exact dual-output grids using replay markers and hardware counters."""

import argparse, csv, json
from pathlib import Path
from statistics import median
from summarize_pmc import root, profile_samples


def decode(marker):
    method, *dims, index = marker.split("_")
    assert len(dims) == 6 and method in ("stock", "single", "paired")
    return (method, "gfx1151/" + "/".join(dims)), int(index)


def summarize(tag, table):
    from lab1100.rdna_linear.paired import prepare

    pairs = json.loads(table.read_text())
    grouped, invalid, per = profile_samples(tag, decode)
    assert not invalid, invalid
    expected = {(mode, key) for key in pairs for mode in ("stock", "single", "paired")}
    assert set(per) == expected, (set(per) - expected, expected - set(per))
    rows = []
    for (mode, key), replays in sorted(per.items()):
        spec = pairs[key]
        shape = tuple(map(int, key.split("/")[1:]))
        assert set(replays) == set(range(5))
        runs = list(replays.values())
        if mode == "paired":
            p = prepare(shape, spec)
            _, _, main, small, _, threads = p.args
            for items in runs:
                (r,) = items
                assert r["symbol"].startswith("_gdn_pair"), r
                assert (
                    r["Workgroup_Size"] == threads
                    and r["Grid_Size"] == (main + small) * threads
                ), (r, p)
        else:
            assert all(len(items) >= 2 for items in runs)
            assert not any(
                s["symbol"].startswith("_gdn_pair") for items in runs for s in items
            )
        signatures = {
            tuple(
                sorted(
                    (s["symbol"], s["Grid_Size"], s["Workgroup_Size"]) for s in group
                )
            )
            for group in runs
        }
        assert len(signatures) == 1
        row = dict(
            key=key,
            method=mode,
            kind=spec["config"]["kernel"],
            replays=len(runs),
            dispatches=len(runs[0]),
            symbols=" / ".join(s["symbol"] for s in runs[0]),
        )
        for col in (
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Block_Size",
            "VGPR_Count",
            "Scratch_Size",
            "FETCH_SIZE",
            "SQ_WAVES_sum",
            "SQ_INSTS_ALL_sum",
        ):
            fn = (
                max
                if col
                in ("Workgroup_Size", "LDS_Block_Size", "VGPR_Count", "Scratch_Size")
                else sum
            )
            row[col] = median(fn(s[col] for s in group) for group in runs)
        rows.append(row)
    with (root / tag / "by_shape.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(pairs), "pairs", len(grouped), "dispatches")
    print(
        "paired scratch",
        sum(r["Scratch_Size"] > 0 for r in rows if r["method"] == "paired"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("table", type=Path)
    a = p.parse_args()
    summarize(a.tag, a.table)
