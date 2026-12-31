"""One independent M512 follow-up to reduce repeated reads of B."""

import os
import subprocess
import sys

from .followup import freeze
from .report import held, read
from .targets import BASE, LIVE, ROOT, case_key, filtered, write

KEY = case_key("111/512")


def grid():
    # B has 64 blocks, and A has eight M blocks. GM8 reuses one B panel
    # for all M blocks. Negative values instead group 4–16 adjacent B
    # panels for one A block, and keep that group for all eight M blocks.
    base = BASE[KEY][0]
    assert LIVE.get(KEY, base) == base
    body = base | {
        "kernel": "epilogue",
        "group_tile_m": 64,
        "group_tile_n": 128,
        "stage_k": 64,
        "waves_m": 2,
        "waves_n": 2,
        "schedule": 0,
        "specialize": 2,
    }
    tests = [
        body | {"group_m": gm, "width": width, "store_cache": cache}
        for gm in (8, -4, -8, -16)
        for width in (44, 54)
        for cache in (0, 3)
    ]
    # Smaller K panels limit VGPR use. Include two DPP controls and the
    # existing GM4 B-load permutation as a reusable production candidate.
    tests += [
        body
        | {
            "group_m": 8,
            "width": width,
            "store_cache": 3,
            "stage_k": bk,
            "specialize": int(width != 22) * 2,
        }
        for width, bk in ((44, 32), (54, 32), (22, 32), (22, 64))
    ]
    tests += [
        body | {"group_m": 4, "width": 44, "store_cache": cache} for cache in (0, 3)
    ]
    return {KEY: [base, *tests]}


def run(module, *args):
    env = os.environ.copy()
    if module == "offline":
        env.update(
            FLYDSL_GPU_ARCH="gfx1151",
            ROCR_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            CUDA_VISIBLE_DEVICES="",
        )
    subprocess.run(
        [sys.executable, "-B", "-u", "-m", "epilogue_lab." + module, *args],
        env=env,
        check=True,
    )


def experiment():
    assert not (ROOT / "warm_search.json").exists(), (
        "Use fresh tags for new experiments"
    )
    write("warm_search", grid())
    run("offline", "--input", "warm_search")
    write("warm_shortlist", filtered("warm_search"))
    run(
        "validate",
        "warm_screen",
        "warm_shortlist",
        "--rounds",
        "16",
        "--seed",
        "451277",
    )
    finalists = freeze(["warm_screen"])
    assert list(finalists) == [KEY] and finalists[KEY][-1] == BASE[KEY][0]
    write("warm_choice", finalists)
    run("offline", "--input", "warm_choice", "--save")
    run(
        "runner",
        "warm_replay",
        "--selected",
        "warm_choice",
        "--cases",
        "111/512",
        "--rounds",
        "4",
        "--seed",
        "997691",
    )
    (check,) = read("warm_replay")
    assert check["tests"][1] == finalists[KEY][0]
    assert "invalid" not in check["extras"]
    for i, seed in enumerate(("610931", "830239")):
        flags = ["--reverse"] if i else []
        run(
            "validate",
            f"warm_hold{i}",
            "warm_choice",
            "--rounds",
            "64",
            "--seed",
            seed,
            "--full",
            *flags,
        )
    held(["warm_hold0", "warm_hold1"], "warm_passed")


if __name__ == "__main__":
    experiment()
