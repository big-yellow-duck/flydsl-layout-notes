"""Check registered-pair geometry and counters for five replays of each method."""

import argparse
import csv
import os
import sys
from collections import Counter
from statistics import median

from review import LAB, PAIRS, F, R, csv_out, obj

sys.path.insert(0, str(LAB))
from pair_counters import decode
from summarize_pmc import profile_samples

METHODS = ("stock", "single", "paired")
SYMBOLS = ("_gdn_pair", "_pair_lane_wmma")


def expected(shape, spec):
    from lab1151.paired_study.prepare import prepare

    p = prepare(shape, spec)
    if spec["config"]["kernel"] == "pair_lane":
        _, blocks, threads = p.args
        return "_pair_lane_wmma", blocks * threads, threads
    _, _, main, small, _, threads = p.args
    return "_gdn_pair", (main + small) * threads, threads


def verify(path, tag):
    folder = path / tag
    pairs = {
        k: v for fam in PAIRS for k, v in obj(path / f"{fam}_pair_routes.json").items()
    }
    assert pairs
    data, invalid, samples = profile_samples(
        str(folder.relative_to(R)), decode, complete=True
    )
    with (folder / "gemm_marker_api_trace.csv").open() as f:
        markers = [
            decode(r["Function"])
            for r in csv.DictReader(f)
            if r["Domain"] == "MARKER_CORE_RANGE_API"
        ]
    assert Counter(markers) == Counter(
        ((mode, key), i) for key in pairs for mode in METHODS for i in range(5)
    )
    want = {(method, key) for method in METHODS for key in pairs}
    assert set(samples) == want
    rows = []
    for (method, key), replays in sorted(samples.items()):
        groups = list(replays.values())
        assert len(groups) >= 3 and set(replays) <= set(range(5)), (
            key,
            method,
            replays,
        )
        assert (
            len(
                {
                    tuple(
                        sorted(
                            (r["symbol"], r["Grid_Size"], r["Workgroup_Size"])
                            for r in group
                        )
                    )
                    for group in groups
                }
            )
            == 1
        )
        if method == "paired":
            prefix, total, width = expected(
                tuple(map(int, key.split("/")[1:])), pairs[key]
            )
            for group in groups:
                (row,) = group
                assert row["symbol"].startswith(prefix)
                assert (row["Grid_Size"], row["Workgroup_Size"]) == (total, width)
                assert row["Scratch_Size"] == 0
        else:
            assert all(
                len(g) >= 2 and not any(v["symbol"].startswith(SYMBOLS) for v in g)
                for g in groups
            )
        row = {
            "key": key,
            "method": method,
            "replays": len(groups),
            "dispatches": len(groups[0]),
            "symbols": " / ".join(v["symbol"] for v in groups[0]),
        }
        for name in (
            "Grid_Size",
            "Workgroup_Size",
            "Scratch_Size",
            "VGPR_Count",
            "LDS_Block_Size",
            "SQ_WAVES_sum",
            "SQ_INSTS_ALL_sum",
            "FETCH_SIZE",
        ):
            reduce = (
                sum
                if name
                in ("Grid_Size", "SQ_WAVES_sum", "SQ_INSTS_ALL_sum", "FETCH_SIZE")
                else max
            )
            row[name] = median(reduce(s[name] for s in batch) for batch in groups)
        rows.append(row)
    csv_out(folder / "by_shape.csv", rows)
    print(
        "Verified",
        len(pairs),
        "keys",
        len(data),
        "dispatches,",
        len(invalid),
        "invalid counter samples",
    )
    print("Accepted replays", Counter(r["replays"] for r in rows))


if __name__ == "__main__":
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("profile", nargs="?", default="proof")
    a = p.parse_args()
    verify(F / a.run, a.profile)
