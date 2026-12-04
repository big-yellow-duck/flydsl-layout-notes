"""Precompile forthcoming W4A8 trials on CPU, using a live sweep's plan files.

Run alongside the GPU workers as an optional accelerator. FlyDSL's normal
disk cache and per-key locks are shared with the tuning processes.
"""

import argparse
import json
import math
import os
import runpy
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from tune_pr_shapes import LESSON, SHARDS, sha256

PHASES = ("refine2", "refine", "strategy")
LESSON_MODULE = None


@dataclass(frozen=True)
class Trial:
    projection: str
    shape: tuple
    candidate: str
    scales: Path
    scale_sha256: str


def initialize_worker(lesson_path):
    os.nice(5)
    os.environ.update(
        HIP_VISIBLE_DEVICES="-1",
        CUDA_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx1201",
        ARCH="gfx1201",
        OMP_NUM_THREADS="1",
    )
    import torch

    torch.set_num_threads(1)
    global LESSON_MODULE
    LESSON_MODULE = runpy.run_path(str(lesson_path))


@lru_cache(maxsize=6)
def scale_flags(path, n, k, expected_sha256):
    import torch

    if path.stat().st_size != n * k // 32 or sha256(path) != expected_sha256:
        raise ValueError(f"checkpoint scale identity mismatch for {path}")
    scales = (
        torch.from_file(str(path), size=n * k // 32, dtype=torch.uint8)
        .view(n, k // 32)
        .int()
    )
    shift = scales - (scales.amax(dim=1, keepdim=True) - 13).clamp_min(1)
    folded = bool(((scales < 255) & (shift >= -15)).all())
    return folded, folded and bool((shift >= -13).all())


def compile_trial(trial):
    import torch
    from flydsl import expr as fx
    from flydsl.compiler.diagnostics import DSLCompileError
    from flydsl.compiler.external_llvm import ExternalLLVMError

    m, n, k = trial.shape
    config = LESSON_MODULE["Config"](**json.loads(trial.candidate))
    LESSON_MODULE["validate_config"](config, trial.shape)
    folded, normal_only = scale_flags(trial.scales, n, k, trial.scale_sha256)
    bm, bn = config.group_tile_m, config.group_tile_n
    panels = math.ceil(n / 16)
    tiles = (
        math.ceil(m / (bm * config.wave_groups_m))
        * math.ceil(n / (bn * config.wave_groups_n))
        * config.wave_groups
    )

    def tensor(shape, dtype):
        return torch.empty(shape, device="meta", dtype=dtype)

    parts, counters = fx.Empty(), fx.Empty()
    if config.split_k > 1:
        parts = tensor((tiles * config.split_k * bm * bn,), torch.float32)
        counters = tensor((tiles * config.compute_threads,), torch.int32)
    launch = LESSON_MODULE["_launch_matmul_mxfp4_lanes"]
    try:
        launch._compile_only(
            tensor((m, k), torch.float8_e4m3fn),
            tensor((panels * k * 2,), torch.int32),
            tensor((panels * k // 2,), torch.uint8),
            tensor((panels * 16,), torch.int32),
            tensor((m, n), torch.bfloat16),
            parts,
            counters,
            m,
            n,
            k,
            stream=fx.Stream(0),
            GROUP_TILE_M=bm,
            GROUP_TILE_N=bn,
            STAGE_K=config.stage_k,
            WAVES_M=config.waves_per_group_m,
            WAVES_N=config.waves_per_group_n,
            WAVE_GROUPS_M=config.wave_groups_m,
            WAVE_GROUPS_N=config.wave_groups_n,
            K_UNROLL=config.k_unroll,
            RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
            LEFT_CACHE_MODIFIER=config.left_cache_modifier,
            LEFT_IN_REGISTERS=config.left_in_registers,
            RIGHT_IN_REGISTERS=config.right_in_registers,
            GROUP_M=config.traversal_group_m,
            SPLIT_K=config.split_k,
            B_LDS_PLAN=config.lds_rows(bn),
            FOLDED=folded,
            NORMAL_ONLY=normal_only,
            FRAGMENT_LDS=config.b_lds_layout == "fragment",
            PANEL_WAVES=config.panel_waves,
            **(
                {"LDS_BUFFERS": config.lds_buffers}
                if hasattr(config, "lds_buffers")
                else {}
            ),
        )
    except (DSLCompileError, ExternalLLVMError) as error:
        return str(error)
    finally:
        # The workers only need the serialized artifacts. Retaining all IR in
        # memory would grow the process throughout a long sweep.
        launch._last_compiled = None
        launch._mem_cache.clear()
        if launch.cache_manager is not None:
            launch.cache_manager.memory_cache.clear()


def pending(root, weights, shard, attempted, lesson_sha256):
    for projection in SHARDS[shard]:
        for directory in (root / projection).glob("*"):
            winner = directory / "winner.json"
            phases = PHASES
            if winner.exists():
                if not (directory / "challenge-plan.json").exists():
                    continue
                if (
                    json.loads(winner.read_text()).get("confirmation_phase")
                    == "challenge-confirm"
                ):
                    continue
                phases = ("challenge",)
            meta = directory / "identity.json"
            if not meta.exists():
                continue
            identity = json.loads(meta.read_text())
            if identity["source_sha256"] != lesson_sha256:
                raise ValueError(f"lesson source differs from sweep identity in {meta}")
            try:
                active = set(
                    json.loads((directory / "inflight.json").read_text())["ids"]
                )
            except FileNotFoundError:
                active = set()
            records = directory / "trials.jsonl"
            if records.exists():
                active.update(
                    json.loads(row)["id"]
                    for row in records.read_bytes().splitlines(keepends=True)
                    if row.endswith(b"\n")
                )
            for phase in phases:
                plan = directory / f"{phase}-plan.json"
                if not plan.exists():
                    continue
                for fields in reversed(json.loads(plan.read_text())):
                    candidate = json.dumps(
                        fields, sort_keys=True, separators=(",", ":")
                    )
                    trial = Trial(
                        projection,
                        tuple(identity["shape"]),
                        candidate,
                        weights / f"{projection}.weight_scale.u8",
                        identity["weights"]["weight_scale"],
                    )
                    if candidate not in active and trial not in attempted:
                        yield trial


def work(args):
    attempted = set()
    lesson_sha256 = sha256(args.lesson)
    idle_since = time.monotonic()
    shard_order = deque(args.shards)
    count = 0
    while time.monotonic() - idle_since < args.idle_seconds:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
            initargs=(args.lesson,),
        ) as pool:
            running = {}
            try:
                while time.monotonic() - idle_since < args.idle_seconds or running:
                    while len(running) < args.workers:
                        trial = None
                        for _ in range(len(shard_order)):
                            shard = shard_order[0]
                            shard_order.rotate(-1)
                            trial = next(
                                pending(
                                    args.run_dir,
                                    args.weights,
                                    shard,
                                    attempted,
                                    lesson_sha256,
                                ),
                                None,
                            )
                            if trial is not None:
                                break
                        if trial is None:
                            break
                        attempted.add(trial)
                        running[pool.submit(compile_trial, trial)] = (
                            trial,
                            time.monotonic(),
                        )
                    if not running:
                        time.sleep(1)
                        continue
                    completed, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                    for future in completed:
                        trial, start = running.pop(future)
                        label = f"{trial.projection} M={trial.shape[0]}"
                        try:
                            error = future.result()
                        except BrokenProcessPool:
                            raise
                        except (OSError, RuntimeError, ValueError) as failure:
                            error = str(failure)
                        if error is not None:
                            print(f"{label} prebuild failed: {error}", flush=True)
                        else:
                            count += 1
                            print(
                                f"{label} ready in {time.monotonic() - start:.2f}s",
                                flush=True,
                            )
                        idle_since = time.monotonic()
            except BrokenProcessPool:
                # A failed native compiler stays isolated from the GPU worker.
                # Leave this pool's unfinished candidates for the GPU worker.
                print("CPU compiler pool exited; restarting lookahead", flush=True)
                idle_since = time.monotonic()
    print(f"Prepared {count} trial artifacts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--idle-seconds", type=int, default=300)
    args = parser.parse_args()
    if min(args.workers, args.idle_seconds) < 1:
        parser.error("--workers and --idle-seconds must be positive")
    work(args)


if __name__ == "__main__":
    main()
