"""Screen stage-local FP8 layouts on the actual lesson 07 schedules."""

import argparse
import csv
import multiprocessing
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "auto-width/course"))
from sweep import (
    REPO,
    ROWS,
    SHAPES,
    SOURCE,
    compile_one,
    init,
    safe,
    setup,
    time_graphs,
)

LESSONS = (REPO / SOURCE).parent
MODES = ("padding", "baseline", "padding_swizzle", "pad16", "swizzle")


def schedules(n, k, focus=False):
    import previous
    import solution

    configs, choices, seen = {}, {}, {}
    for m in ROWS:
        old = previous.PRESETS[m, n, k]
        tile = seen.setdefault(old, m)
        control = f"{tile}_07"
        configs[control] = (previous, old)
        args = asdict(old)
        del args["b_lds_mode"]
        tags = [control]
        modes = MODES
        if focus:
            modes = ["swizzle"]
            if old.stage_k == 64:
                modes.append("lanes")
            if not old.left_in_registers:
                modes.extend(["swizzle_a", "swizzle_b"])
        for mode in modes:
            cfg = solution.NvFp4GemmConfig(**args, lds_mode=mode)
            solution._validate_schedule(cfg)
            tag = f"{tile}_{mode}"
            configs[tag] = (solution, cfg)
            tags.append(tag)
        if focus and m >= 128:
            # Retest depth and unroll after changing LDS usage.
            for width, depth, unroll, t in (
                (64, 128, 1, 4),
                (128, 64, 2, 4),
                (128, 64, 1, 4),
            ):
                for mode in ("swizzle", "padding"):
                    alt = solution.NvFp4GemmConfig(
                        128,
                        width,
                        depth,
                        2,
                        2,
                        t,
                        k_unroll=unroll,
                        left_in_registers=False,
                        lds_mode=mode,
                    )
                    if alt in [configs[tag][1] for tag in tags[1:]]:
                        continue
                    label = f"alt_{width}_{depth}_u{unroll}_{mode}"
                    configs[label] = (solution, alt)
                    tags.append(label)
        choices[m] = tags
    return configs, choices


def focused(n, k):
    return schedules(n, k, True)


def shipped(n, k):
    """Check the actual embedded presets, including both parts of row splitting."""
    import previous
    import solution

    configs, choices, seen = {}, {}, {}
    for m in (1, 16, *ROWS):
        tags = []
        for version, mod in (("07", previous), ("08", solution)):
            cfg = mod.default_config(m, n, k, "cuda")
            tag = seen.setdefault((version, cfg), f"{m}_{version}")
            configs[tag] = (mod, cfg)
            tags.append(tag)
        choices[m] = tags
    for version, mod in (("07", previous), ("08", solution)):
        split = mod.default_config(8196, n, k, "cuda")
        assert split.split_row == 8192
        assert (
            split.bulk == mod.PRESETS[8192, n, k]
            and split.tail == mod.PRESETS[16, n, k]
        )
    return configs, choices


def sources(folder):
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    shutil.copy(LESSONS / "08-lds-tuning/solution.py", folder)
    old = (LESSONS / "07-single-pass-repack/solution.py").read_text()
    for name in ("_rdna4_nvfp4_wmma", "_repack_impl"):
        old = old.replace(name, name + "_previous")
    (folder / "previous.py").write_text(old)
    setup(folder)


def search(folder, proj, workers, focus, verify):
    sources(folder)
    import torch

    torch.set_num_threads(2)
    n, k = SHAPES[proj]
    factory = shipped if verify else (focused if focus else schedules)
    configs, choices = factory(n, k)
    if focus:
        proj += "_focus"
    elif verify:
        proj += "_final"
    print(proj, "compiling", len(configs), flush=True)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init,
        initargs=(folder, n, k, factory),
    ) as pool:
        records = []
        for r in pool.map(compile_one, configs):
            if "b_lds_mode" in r:
                r["lds_mode"] = r.pop("b_lds_mode")
            records.append(r)
            print(r["tag"], r["vgpr_count"], r["vgpr_spill_count"], flush=True)
    with (ROOT / f"{proj}_isa.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    eligible = {r["tag"] for r in records if safe(r)}
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / f"{proj}_times.csv").open("w") as f,
    ):
        writer = csv.DictWriter(
            f, fieldnames=["m", "seed", "tag", "prepared", "raw"], lineterminator="\n"
        )
        writer.writeheader()
        if verify:
            assert eligible == set(configs)
            hashes = {r["tag"]: r["isa"] for r in records}
            import previous
            import solution

            choices[8196] = ["8196_07", "8196_08"]
            for tag, mod in zip(choices[8196], (previous, solution), strict=True):
                configs[tag] = (mod, mod.default_config(8196, n, k, "cuda"))
            for m, tags in choices.items():
                bulk = choices[8192] if m == 8196 else tags
                unchanged = hashes[bulk[0]] == hashes[bulk[1]]
                for seed in (
                    (11003,) if unchanged else (11003, 11113, 11213, 11311, 11411)
                ):
                    writer.writerows(time_graphs(m, n, k, seed, tags, configs, True))
                print("verified", m, "unchanged" if unchanged else "new", flush=True)
                f.flush()
                torch.cuda.empty_cache()
            return
        for m, tags in choices.items():
            assert tags[0] in eligible
            valid = [t for t in tags if t in eligible]
            screen = time_graphs(
                m, n, k, 9413 if focus else 9091, valid, configs, False
            )
            writer.writerows(screen)
            top = sorted(screen[1:], key=lambda r: r["prepared"])[:2]
            final = list(dict.fromkeys([tags[0], *[r["tag"] for r in top]]))
            print("timing", m, [(r["tag"], r["prepared"]) for r in screen], flush=True)
            for seed in (9511, 9623, 9733) if focus else (9199, 9293, 9391):
                writer.writerows(time_graphs(m, n, k, seed, final, configs, True))
            f.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection", choices=SHAPES)
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--focus", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        search(Path(tmp), args.projection, args.workers, args.focus, args.verify)
