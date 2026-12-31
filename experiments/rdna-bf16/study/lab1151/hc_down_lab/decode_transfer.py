"""Transfer the J1 W16 graph winners to M=6 through 8 beside the installed routes."""

import argparse
import csv
import json
import os

from .grid import ROOT, read, route, save


def candidates(m):
    body = read("low_pass")
    seen = []
    for source in (1, 3, 5):
        (s,) = body[route(source)]
        assert s["kernel"] == "row_dot" and s["waves"] == 16
        if s not in seen:
            yield s
            seen.append(s)
    for change in (
        {"cache": 3, "rotate": 1},
        {"cache": 6, "rotate": 0, "unroll": 1},
        {"cache": 6, "rotate": 1, "reduction": 2},
        {"cache": 0, "rotate": 1, "reduction": 2},
        {"cache": 6, "rotate": 3, "reduction": 2},
        {"cache": 6, "chains": 2},
        {"cache": 6, "chains": 4},
        {"cache": 6, "cols": 2},
        {"cache": 6, "waves": 8, "cols": 2},
    ):
        spec = {**body[route(5)][0], **change}
        if spec not in seen:
            seen.append(spec)
            yield spec
    assert 6 <= m <= 8 and len(seen) == 12


def inspect():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    from lab1151 import isa

    current = read("read_installed")
    raw = {route(m): [current[route(m)], *candidates(m)] for m in (6, 7, 8)}
    save("decode_raw", raw)
    isa.main([ROOT / "decode_raw.json"], ROOT / "decode_isa.csv")
    out = {key: [] for key in raw}
    seen = set()
    with (ROOT / "decode_isa.csv").open() as f:
        for r in csv.DictReader(f):
            k = r["key"]
            spec = json.loads(r["spec"])
            assert spec in raw[k] and r["part"] == "0" and r["wavefront_size"] == "32"
            if any(
                int(r[p])
                for p in (
                    "scratch",
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            token = (k, r["digest"])
            if token not in seen:
                seen.add(token)
                out[k].append(spec)
    for k, pool in out.items():
        assert pool[0] == current[k] and len(pool) > 2
        print(k, len(pool) - 1, "new binaries")
    save("decode_grid", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true", required=True)
    p.parse_args()
    inspect()
