"""Retune automatic copies independently for each published WMMA kernel."""

import argparse
import contextlib
import csv
import io
import multiprocessing
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
from compare import REPO, SHAPES, SOURCE, audit, measure, original_wmma
from retune import safe, setup

ROWS = (32, 48, 64, 96, 128, 256, 384, 512, 1024, 2048, 4096, 8192)


def schedules(n, k):
    import previous
    import solution

    C = solution.NvFp4GemmConfig
    schedules = {}
    choices = {}
    controls = {}
    for m in ROWS:
        control = previous.default_config(m, n, k, "cuda")
        name = controls.setdefault(control, f"old{m}")
        schedules[name] = previous, control
        args = asdict(control)
        del args["paired_weight_loads"]
        pool = [C(**args)]
        if m <= 128:
            pool += [
                C(32, 64, 64, 1, 4),
                C(64, 64, 64, 2, 2),
                C(64, 64, 32, 2, 1),
                C(96, 64, 64, 2, 2),
                C(128, 64, 64, 2, 2),
            ]
        if 96 <= m <= 512:
            pool += [
                C(h, 64, 64, 2, 2, t, k_unroll=u, left_in_registers=False)
                for h, t, u in [(96, 4, 2), (128, 1, 1), (128, 4, 1), (128, 4, 2)]
            ]
        if 256 <= m <= 512:
            pool.append(C(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False))
        if m >= 128:
            pool += [
                C(128, 128, 64, 2, 2, t, k_unroll=u, left_in_registers=False)
                for t, u in [(1, 1), (2, 1), (4, 1), (4, 2), (8, 1), (16, 1)]
            ]
        if 256 <= m <= 512:
            pool.append(C(128, 128, 32, 2, 2, 4, left_in_registers=False))
            if hasattr(control, "lds_buffers"):
                for depth in (32, 64):
                    pool.append(
                        C(
                            128,
                            128,
                            depth,
                            2,
                            2,
                            4,
                            left_in_registers=False,
                            lds_buffers=2,
                        )
                    )
        choices[m] = [name]
        for c in dict.fromkeys(pool):
            solution._validate_schedule(c)
            tag = f"{c.group_tile_m}x{c.group_tile_n}x{c.stage_k}_w{c.waves_per_group_m}{c.waves_per_group_n}_u{c.k_unroll}_t{c.traversal_group_m}_b{getattr(c, 'lds_buffers', 1)}"
            if c.left_in_registers:
                tag += "_reg"
            if c.split_k > 1:
                tag += f"_s{c.split_k}"
            assert schedules.setdefault(tag, (solution, c)) == (solution, c)
            choices[m].append(tag)
    return schedules, choices


def init(folder, n, k, factory=schedules):
    global DUMP, PROBE, CONFIGS
    DUMP = folder / str(os.getpid())
    DUMP.mkdir()
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(DUMP)
    )
    import torch
    from tune import fixture

    torch.set_num_threads(1)
    with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
        (a, p, _), out, _ = fixture(1, n, k, 5513)
        PROBE = a, p, out
    CONFIGS, _ = factory(n, k)


def compile_one(key):
    import torch

    mod, c = CONFIGS[key]
    a, p, out = PROBE
    with torch.inference_mode():

        def run():
            mod.matmul_nvfp4_repacked(a, p, config=c, out=out)

        meta = audit({}, DUMP, run, mod, c)
        jit = mod._launch_nvfp4_wmma
        cache_key, artifact = jit._last_compiled
        jit.cache_manager.set(jit._cache_key_to_str(cache_key), artifact)
        torch.cuda.synchronize()
    args = asdict(c)
    args.pop("paired_weight_loads", None)
    return dict(tag=key, **meta, **{k: v for k, v in args.items() if k != "stage_k"})


def time_graphs(m, n, k, seed, tags, configs, confirm):
    import torch
    from screen import graph
    from tune import fixture

    cases = [fixture(m, n, k, seed + i) for i in range(3 if confirm else 1)]
    graphs = {}
    expected = None
    for tag in tags:
        mod, c = configs[tag]
        for mode in ("prepared", "raw") if confirm else ("prepared",):

            def run(mod=mod, c=c, mode=mode):
                for (a, p, raw), out, _ in cases:
                    weights = mod.repack_nvfp4_weights(*raw) if mode == "raw" else p
                    mod.matmul_nvfp4_repacked(a, weights, config=c, out=out)

            g = graph(run)
            assert mod._launch_nvfp4_wmma._last_compiled is None, tag
            graphs[tag, mode] = g
            for _, out, _ in cases:
                out.fill_(float("nan"))
            g.replay()
            if expected is None:
                expected = [out.clone() for _, out, _ in cases]
            for (_, out, (rr, cc, ref)), want in zip(cases, expected, strict=True):
                torch.testing.assert_close(
                    out[rr[:, None], cc].cpu(), ref, atol=0, rtol=0
                )
                assert torch.equal(want, out), (m, tag, mode)
    times = measure(graphs, seed)
    return [
        {
            "m": m,
            "seed": seed,
            "tag": tag,
            "prepared": round(times[tag, "prepared"] / len(cases), 3),
            "raw": round(times[tag, "raw"] / len(cases), 3) if confirm else "",
        }
        for tag in tags
    ]


def reusable(step, proj, results):
    """Reuse measured rows only when every screened binary and control matches."""
    if step not in (5, 6):
        return {}
    reuse = {}
    for source in range(4, step):
        with (HERE / f"{source:02d}_{proj}_isa.csv").open() as f:
            old = {r["tag"]: r["isa"] for r in csv.DictReader(f)}
        same = {r["tag"] for r in results if old.get(r["tag"]) == r["isa"]}
        rows = {}
        with (HERE / f"{source:02d}_{proj}_times.csv").open() as f:
            for r in csv.DictReader(f):
                if not r["raw"]:
                    rows.setdefault(int(r["m"]), []).append(r["tag"])
        for m, tags in rows.items():
            reuse[m] = tags if set(tags) <= same else []
    return reuse


def prior_winner(proj, m):
    """Keep the earlier automatic-width prototype in the lesson 07 finals."""
    if m in (64, 96):
        return f"{m}x64x64_w22_u2_t1_b1_reg"
    sweep = proj + "_256" if m == 256 else proj
    with (HERE.parent / "retune/summary.csv").open() as f:
        return next(
            (
                r["tag128"]
                for r in csv.DictReader(f)
                if r["sweep"] == sweep and int(r["m"]) == m and r["metric"] == "raw"
            ),
            None,
        )


def sweep(folder, step, proj, workers):
    n, k = SHAPES[proj]
    prefix = f"{step:02d}_{proj}"
    source = next((REPO / SOURCE).parent.glob(f"{step:02d}-*/solution.py"))
    shutil.copy(source, folder)
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    old = (
        original_wmma(step)
        .replace("_rdna4_nvfp4_wmma", "_rdna4_nvfp4_wmma_old")
        .replace("_repack_impl", "_repack_impl_old")
    )
    (folder / "previous.py").write_text(old)
    setup(folder)
    import torch

    torch.set_num_threads(2)
    configs, choices = schedules(n, k)
    print(prefix, "compiling", len(configs), flush=True)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init,
        initargs=(folder, n, k),
    ) as pool:
        results = list(pool.map(compile_one, configs))
    with (HERE / f"{prefix}_isa.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    accepted = {row["tag"] for row in results if safe(row)}
    print(prefix, "spill free", len(accepted), flush=True)
    reuse = reusable(step, proj, results)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (HERE / f"{prefix}_times.csv").open("w") as f,
    ):
        writer = csv.DictWriter(
            f, fieldnames=["m", "seed", "tag", "prepared", "raw"], lineterminator="\n"
        )
        writer.writeheader()
        for m, tags in choices.items():
            assert tags[0] in accepted
            valid = [x for x in tags if x in accepted]
            if reuse.get(m) == valid:
                print(prefix, m, "same ISA", flush=True)
                continue
            screen = time_graphs(m, n, k, 8101, valid, configs, False)
            writer.writerows(screen)
            best = sorted(screen[1:], key=lambda r: r["prepared"])[:3]
            finalists = list(
                dict.fromkeys([tags[0], *[r["tag"] for r in best], screen[1]["tag"]])
            )
            if step == 7:
                prior = prior_winner(proj, m)
                if prior and prior not in finalists:
                    assert prior in valid
                    finalists.append(prior)
            for seed in (8209, 8311, 8419):
                writer.writerows(time_graphs(m, n, k, seed, finalists, configs, True))
            f.flush()
            print(prefix, m, best[0]["tag"], flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=(1, 4, 5, 6, 7))
    parser.add_argument("projection", choices=SHAPES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        sweep(Path(tmp), args.step, args.projection, args.workers)
