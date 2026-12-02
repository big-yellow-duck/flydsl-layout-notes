"""Tune checkpoint-native lesson 03 and cooperative fused 05 with the pinned PR planner."""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import runpy
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
from benchmark_fused_repack import EXPERIMENT, LESSONS, load_variants
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for
from pruned_paired_build import prebuild
from pruned_paired_space import PR_COMMIT, phases
from tune_pruned_lessons import cache_release, key, prepare_worker

NAMES = {3: "matmul_mxfp4_w4a16", 5: "matmul_checkpoint_paired_k"}
BRIDGES = {3: "matmul_mxfp4_w4a16", 5: "matmul_mxfp4_paired_k"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def build(job):
    path, number, shape, config = job
    result = prebuild(number, shape, 64, config, checkpoint_kernel=path)
    return None if result["ok"] else result["error"]


def measure(bench, candidates, raw, scales, a, expected, seed, *, screen=False):
    storage = torch.full((expected.numel() + 16,), -99, dtype=a.dtype, device=a.device)
    out = storage[:-16].view_as(expected)
    names = list(candidates)
    random.Random(seed).shuffle(names)
    graphs, errors = {}, {}
    for name in names:
        launch, cfg = candidates[name]
        try:
            graphs[name] = bench["capture"](
                partial(launch, a, raw, scales, out=out, config=cfg),
                partial(raw.bitwise_xor_, 0x88),
                out,
                storage[-16:],
                expected,
                1,
            )
        except AssertionError as error:
            if not screen:
                raise
            errors[name] = str(error)[:500]
    for _ in range(2 if screen else 4):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    _, ms, orders = bench["measure"](
        graphs, 1, 3 if screen else 7, 2 if screen else 6, seed
    )
    return {"seed": seed, "ms": ms, "orders": orders}, errors


def case(args, directory, row, modules, bench, pool, raw, scales, expected_for):
    shape = tuple(row["shape"])
    directory.mkdir(exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    signature = {
        "shape": shape,
        "projection": row["projection"],
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "pr_commit": PR_COMMIT,
        "checkpoint": json.loads((args.weights / "manifest.json").read_text())[
            "revision"
        ],
        "kernels": {i: digest(module["__file__"]) for i, module in modules.items()},
    }
    identity = directory / "metadata.json"
    if identity.exists() and json.loads(identity.read_text()) != json.loads(
        json.dumps(signature)
    ):
        raise ValueError(f"Inputs or kernels changed in {directory}")
    write_json(identity, signature)
    result_path = directory / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    m, _, k = shape
    a = activation(m, k, 4111).cuda()
    expected = expected_for(a)
    routes, winners = {}, {}
    for number, module in modules.items():
        launch = module[NAMES[number]]
        path = Path(module["__file__"])
        incumbent = row["configs"]["03_native" if number == 3 else "05_cooperative"]
        route = directory / f"{number:02d}.jsonl"
        records = (
            {
                key(r["config"]): r
                for r in map(json.loads, route.read_text().splitlines())
            }
            if route.exists()
            else {}
        )
        history, counts, strict = {}, {}, set()
        for phase, candidates in phases(args.aiter, shape, number, 64, history, module):
            by_key = {key(c): (pr, c) for pr, c in candidates}
            counts[phase] = len(by_key)
            strict.update(by_key)
            fields = [c for tag, (_, c) in by_key.items() if tag not in records]
            # Start expensive LLVM jobs first to avoid a long serial tail.
            fields.sort(
                key=lambda c: (
                    c["group_tile_m"]
                    * c["group_tile_n"]
                    * c["k_unroll"]
                    * c["stage_k"]
                    / (c["waves_per_group_m"] * c["waves_per_group_n"])
                ),
                reverse=True,
            )
            print(directory.name, number, phase, "build", len(fields), flush=True)
            failures = {
                key(c): err
                for c, err in zip(
                    fields,
                    pool.map(build, [(path, number, shape, c) for c in fields]),
                    strict=True,
                )
                if err
            }
            random.Random(4111).shuffle(fields)
            with route.open("a", buffering=1) as log:
                for start in range(0, len(fields), 8):
                    batch = fields[start : start + 8]
                    options = {
                        str(i): (launch, module["Config"](**c))
                        for i, c in enumerate(batch)
                        if key(c) not in failures
                    }
                    timing, errors = measure(
                        bench,
                        options,
                        raw,
                        scales,
                        a,
                        expected,
                        4111 + start,
                        screen=True,
                    )
                    for i, c in enumerate(batch):
                        tag = key(c)
                        record = {"phase": phase, "config": c}
                        if tag in failures:
                            record["compile_error"] = failures[tag][:500]
                        elif str(i) in errors:
                            record["incorrect"] = errors[str(i)]
                        else:
                            record["ms"] = timing["ms"][str(i)]
                        records[tag] = record
                        log.write(json.dumps(record, separators=(",", ":")) + "\n")
                    cache_release(module, BRIDGES[number])
                    if start % 128 == 0:
                        print(
                            directory.name,
                            number,
                            phase,
                            "screen",
                            start + len(batch),
                            "/",
                            len(fields),
                            flush=True,
                        )
            for tag, (pr, c) in by_key.items():
                history[pr] = (
                    median(records[tag]["ms"]) if "ms" in records[tag] else None
                )
        eligible = [tag for tag in strict if "ms" in records[tag]]
        leaders = sorted(eligible, key=lambda tag: (median(records[tag]["ms"]), tag))[
            :8
        ]
        shortlist = {str(i): records[tag]["config"] for i, tag in enumerate(leaders)}
        if incumbent not in shortlist.values():
            if key(incumbent) in records and "ms" not in records[key(incumbent)]:
                raise ValueError("Previous incumbent failed correctness")
            shortlist["incumbent"] = incumbent
        errors = list(
            pool.map(build, [(path, number, shape, c) for c in shortlist.values()])
        )
        if any(errors):
            raise RuntimeError(f"Finalist failed to build: {errors}")
        options = {
            name: (launch, module["Config"](**c)) for name, c in shortlist.items()
        }
        selection = []
        for seed in range(4201, 4204):
            act = activation(m, k, seed).cuda()
            sample, _ = measure(
                bench, options, raw, scales, act, expected_for(act), seed
            )
            selection.append(sample)
            module["_workspace_for"].cache_clear()

        def score(name, selection=selection):
            return median(
                median(x / y for x, y in zip(s["ms"][name], s["ms"]["0"], strict=True))
                for s in selection
            )

        best = min(shortlist, key=score)
        label = f"lesson{number:02d}"
        winners[label] = options[best]
        routes[label] = {
            "phases": counts,
            "unique": len(strict),
            "correct": len(eligible),
            "shortlist": shortlist,
            "selection": selection,
            "winner": best,
            "config": shortlist[best],
            "in_pr_space": key(shortlist[best]) in strict,
        }
    verification = []
    for seed in range(4301, 4308):
        act = activation(m, k, seed).cuda()
        sample, _ = measure(bench, winners, raw, scales, act, expected_for(act), seed)
        verification.append(sample)
        for module in modules.values():
            module["_workspace_for"].cache_clear()
    medians = {
        name: median(median(s["ms"][name]) for s in verification) for name in winners
    }
    changes = [
        median(
            100 * (x / y - 1)
            for x, y in zip(s["ms"]["lesson05"], s["ms"]["lesson03"], strict=True)
        )
        for s in verification
    ]
    result = signature | {
        "routes": routes,
        "verification": verification,
        "median_ms": medians,
        "paired_change_percent": changes,
    }
    write_json(result_path, result)
    print("FINISHED", directory.name, medians, changes, flush=True)
    return result


def archive_trials(work, output, cases):
    """Preserve the per-config screen records and cross-check the published winners."""
    archive = output.with_suffix(".trials.tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for case in cases:
            directory = work / f"{case['projection']}-{case['shape'][0]}"
            for number in (3, 5):
                route = case["routes"][f"lesson{number:02d}"]
                journal = directory / f"{number:02d}.jsonl"
                records = [
                    json.loads(line) for line in journal.read_text().splitlines()
                ]
                unique = {key(r["config"]) for r in records}
                correct = {key(r["config"]) for r in records if "ms" in r}
                assert len(records) == len(unique) == route["unique"]
                assert len(correct) == route["correct"]
                assert (key(route["config"]) in correct) == route["in_pr_space"]
                assert route["shortlist"][route["winner"]] == route["config"]
                assert [s["seed"] for s in route["selection"]] == list(
                    range(4201, 4204)
                )
                tar.add(journal, arcname=str(journal.relative_to(work)))
            assert [s["seed"] for s in case["verification"]] == list(range(4301, 4308))
    return {"file": archive.name, "sha256": digest(archive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "aiter", "work", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        FLYDSL_GPU_ARCH="gfx1151",
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
        FLYDSL_RUNTIME_RUN_ONLY="1",
        FLYDSL_RUNTIME_CACHE_DIR=str(args.work / "cache"),
    )
    torch.set_num_threads(4)
    prior = json.loads(
        (
            EXPERIMENT / "results/checkpoint-native-vs-fused-paired-k-gfx1151.json"
        ).read_text()
    )
    assert (
        prior["checkpoint"]
        == json.loads((args.weights / "manifest.json").read_text())["revision"]
    )
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"

    with TemporaryDirectory(dir=args.work) as tmp:
        winners = json.loads(
            (EXPERIMENT / "results/pruned-lessons-fefed2a.json").read_text()
        )
        _, _, _, cooperative, _, _ = load_variants(Path(tmp), winners)
        modules = {
            3: runpy.run_path(str(LESSONS / "03-fused-dequant-matmul/solution.py")),
            5: cooperative,
        }
        assert digest(cooperative["__file__"]) == prior["source_sha256"]["cooperative"]
        assert digest(modules[3]["__file__"]) == prior["source_sha256"]["03"]
        bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
        cases = []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=prepare_worker,
        ) as pool:
            for proj in ("mlp_down", "mlp_gate_up"):
                group = [r for r in prior["rows"] if r["projection"] == proj]
                _, n, k = group[0]["shape"]
                raw, scales, dense = inputs(args.weights, proj, n, k)
                expected_for = reference_for(dense.float())
                for row in group:
                    cases.append(
                        case(
                            args,
                            args.work / f"{proj}-{row['shape'][0]}",
                            row,
                            modules,
                            bench,
                            pool,
                            raw,
                            scales,
                            expected_for,
                        )
                    )
        write_json(
            args.output,
            {
                "method": "Unmodified AITER pruned strategy and measured cache phases, 32 cache finalists per kernel, actual raw inputs. Eight screen leaders plus the incumbent per route, three selection seeds, seven fresh held-out seeds, seven shuffled batches of six single-GEMM graph replays per seed. Milliseconds per GEMM, including fused repacking. Negative paired percentage means lesson 05 is faster.",
                "trials": archive_trials(args.work, args.output, cases),
                "rows": cases,
            },
        )


if __name__ == "__main__":
    main()
