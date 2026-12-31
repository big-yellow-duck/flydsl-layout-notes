"""Compare a fixed R9700 candidate with the installed 8060S config at M=256."""

import json
import os
from dataclasses import asdict

from . import strip_down
from .grid import ROOT, read, records, route, save
from .isa import inspect


def traffic():
    grid = read("prefill_grid")
    pairs = read("transfer256_hold")
    for m, initial in ((512, 0), (1024, 1)):
        selected = {}
        for spec in grid[route(m)]:
            if spec["kernel"] != "fold_down":
                continue
            if tuple(
                spec[k]
                for k in (
                    "group_tile_n",
                    "wave_rows",
                    "waves_n",
                    "stage_k",
                    "separate",
                    "transpose",
                    "cache",
                    "rotate",
                )
            ) == (64, 16, 1, 64, 0, 0, 0, 0):
                selected[spec["tail"]] = spec
        assert set(selected) == {0, 1, 2}
        pairs[route(m)] = {"current": selected[initial], "candidate": selected[2]}
    return pairs


def main():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    path = ROOT.parent / "rdna_linear/routes.json"
    current = json.loads(path.read_bytes())[route(256)]
    p = strip_down.Config(
        group_tile_m=32, group_tile_n=64, stage_k=512, waves_k=8, shift=1, first=1
    )
    info = inspect(256, strip_down, p)
    assert not info["spills"]
    alt = {"kernel": "strip_down", **asdict(p)}
    records("strip_down_256_isa", [{"m": 256, **alt, **info}])
    save("transfer256_hold", {route(256): {"current": current, "candidate": alt}})
    save("m256_base", {route(256): [current]})
    save("traffic", traffic())
    print(current, info["vgpr_count"], info["expected_loads"])


if __name__ == "__main__":
    main()
