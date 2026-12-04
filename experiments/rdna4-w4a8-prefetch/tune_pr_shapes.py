"""Tune the standalone RDNA 4 W4A8 kernel on the exact AITER PR 8835 shape manifest."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import runpy
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
LESSON = (
    HERE.parents[1]
    / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves/solution.py"
)
PR_HEAD = "a51789f81ffbe54d1b45b91367153b311f82d470"
CONFIG_ROOT = f"https://raw.githubusercontent.com/ROCm/aiter/{PR_HEAD}/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
PROJECTIONS = {
    "mlp_gate_up": (34816, 5120),
    "attention_out": (5120, 6144),
    "gdn_ba": (96, 5120),
    "mlp_down": (5120, 17408),
    "gdn_qkvz": (16384, 5120),
    "attention_qkv": (14336, 5120),
}
SHARDS = (tuple(PROJECTIONS)[:3], tuple(PROJECTIONS)[3:])
M_ORDER = (1, 128, 8192, 16, 512, 32, 2048, 64, 256, 4096, 8, 2, 4, 1024, 513, 768)


def atomic_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(directory):
    directory.mkdir(exist_ok=True, parents=True)
    rows = {}
    for name, (n, k) in PROJECTIONS.items():
        filename = f"GEMM-MXFP4-W4A16-N={n}-K={k}.json"
        path = directory / filename
        if not path.exists():
            with urlopen(f"{CONFIG_ROOT}/{filename}", timeout=45) as stream:
                atomic_json(path, json.load(stream))
        data = json.loads(path.read_text())
        expected = {1 << i for i in range(14)}
        if name.startswith("mlp_"):
            expected.update((513, 768))
        if set(data) != {f"M_EQ_{m}" for m in expected}:
            raise ValueError(f"PR shape manifest mismatch in {path}")
        rows[name] = {
            int(label.removeprefix("M_EQ_")): cfg for label, cfg in data.items()
        }
    return rows


def key(config):
    return json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))


def event_path(directory):
    return directory / "trials.jsonl"


def read_events(directory):
    path = event_path(directory)
    if not path.exists():
        return []
    # The writer commits one newline-terminated record at a time.
    with path.open("rb+") as f:
        records = []
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                return records
            if not line.endswith(b"\n"):
                f.truncate(offset)
                return records
            records.append(json.loads(line))


def record(directory, **fields):
    fields["time"] = time.time()
    with event_path(directory).open("a") as f:
        f.write(json.dumps(fields, allow_nan=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def snapshot(directory, tag, factory):
    path = directory / f"{tag}-plan.json"
    if not path.exists():
        atomic_json(path, [asdict(cfg) for cfg in factory()])
    return json.loads(path.read_text())


def first_winner(directory):
    path = directory / "first-winner.json"
    if not path.exists():
        path = directory / "winner.json"
    return json.loads(path.read_text())


def challenge_candidates(lesson, directory, shape, leader, seen):
    # The bounded geometry search can reach its refinement budget before
    # testing high unrolls. Test them at fixed geometry and at a short K stage.
    proposed = [
        replace(leader, stage_k=stage, k_unroll=unroll)
        for stage in dict.fromkeys((leader.stage_k, 16))
        for unroll in (8, 16)
        if stage * unroll <= 1024
    ]
    # Early shapes did not yet have measured neighbors. Read the first pass
    # throughout, so these challengers are independent of second-pass order.
    m = shape[0]
    neighbors = sorted(
        (
            p.parent
            for p in directory.parent.glob("*/winner.json")
            if p.parent != directory
        ),
        key=lambda d: (abs(math.log2(int(d.name) / m)), int(d.name)),
    )
    other = 0
    for d in neighbors:
        config = lesson.Config(**first_winner(d)["config"])
        if key(config) in seen or config in proposed:
            continue
        try:
            lesson.validate_config(config, shape)
        except ValueError:
            continue
        proposed.append(config)
        other += 1
        if other == 3:
            break
    valid = []
    for config in dict.fromkeys(proposed):
        if key(config) in seen:
            continue
        try:
            lesson.validate_config(config, shape)
        except ValueError:
            continue
        valid.append(config)
    return valid


def experiment_settings(args):
    return {
        "physical_device": os.getenv("HIP_VISIBLE_DEVICES"),
        "pr_head": PR_HEAD,
        "source_sha256": sha256(args.lesson),
        "measurement_sha256": sha256(HERE / "tune_measure.py"),
        "search_sha256": sha256(HERE / "tune_candidates.py"),
        "screen_rounds": args.screen_rounds,
        "confirm_rounds": args.confirm_rounds,
        "explore": args.explore,
        "refine": args.refine,
        "finalists": args.finalists,
    }


def run_shape(args, seeds):
    import torch
    from tune_candidates import refine_candidates, strategy_candidates
    from tune_measure import MeasurementEngine

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise ValueError("Choose one physical board with HIP_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    if arch != "gfx1201":
        raise ValueError(f"Expected gfx1201, got {arch}")
    name, m = args.projection, args.one_m
    n, k = PROJECTIONS[name]
    shape = (m, n, k)
    directory = args.run_dir / name / str(m)
    lesson = runpy.run_path(str(args.lesson))
    candidate_api = SimpleNamespace(
        Config=lesson["Config"], validate_config=lesson["validate_config"]
    )
    config_class = lesson["Config"]
    qs = []
    hashes = {}
    for kind, width in (("weight", k // 2), ("weight_scale", k // 32)):
        path = args.weights / f"{name}.{kind}.u8"
        if path.stat().st_size != n * width:
            raise ValueError(f"Incorrect tensor size for {path}")
        hashes[kind] = sha256(path)
        qs.append(
            torch.from_file(str(path), size=n * width, dtype=torch.uint8)
            .reshape(n, width)
            .cuda()
        )
    identity = {
        "shape": shape,
        "projection": name,
        "arch": arch,
        "device": props.name,
        "cu_count": props.multi_processor_count,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "weights": hashes,
        "pr_seed": seeds[name][m],
        **experiment_settings(args),
    }
    meta = directory / "identity.json"
    if meta.exists() and json.loads(meta.read_text()) != json.loads(
        json.dumps(identity)
    ):
        raise ValueError(
            f"Checkpoint identity mismatch in {meta}. Use a separate run directory."
        )
    atomic_json(meta, identity)
    engine = MeasurementEngine(lesson)
    problem = engine.problem(shape, *qs, seed=8519)
    incumbent = lesson["default_config"](
        *shape, problem.folded, torch.device("cuda", 0)
    )

    def warm_starts():
        selected = []
        # Prioritize same-projection measured W4A8 neighbors and the upstream row.
        completed = []
        for p in (args.run_dir / name).glob("*/winner.json"):
            completed.append(
                (
                    abs(math.log2(m / int(p.parent.name))),
                    json.loads(p.read_text())["config"],
                )
            )
        for _, fields in sorted(completed, key=lambda pair: pair[0])[:2]:
            selected.append(config_class(**fields))
        existing = lesson["measured_configs"]()
        near = sorted(
            existing,
            key=lambda s: (
                s[1:] != (n, k),
                abs(math.log2(s[0] / m)),
                abs(math.log2(s[1] / n)),
            ),
        )
        selected.extend(existing[s] for s in near[:2])
        for other in sorted(seeds[name], key=lambda v: abs(math.log2(v / m)))[:3]:
            fields = dict(seeds[name][other])
            fields["b_lds_layout"] = fields.pop("b_lds_mode")
            selected.append(config_class(**fields))
        return list(dict.fromkeys(selected))

    rows = read_events(directory)
    rejected = {r["id"] for r in rows if r["phase"] == "native_failure"}

    def phase(tag, proposed, pb, rounds):
        rows_by_id = {r["id"]: r["row"] for r in rows if r["phase"] == tag}
        configs = {key(c): c for c in proposed}
        pending = {
            i: c
            for i, c in configs.items()
            if i not in rows_by_id and i not in rejected
        }
        # Shuffle interleaves slow and fast families within memory-bounded batches.
        ids = list(pending)
        random.Random(8519 + sum(map(ord, tag))).shuffle(ids)
        single = (directory / "recover-single").exists()
        width = 1 if single else 8 if "confirm-" in tag else 4

        def saved(i, row):
            rows_by_id[i] = row
            record(directory, phase=tag, id=i, row=row)

        for idx in range(0, len(ids), width):
            batch = {i: pending[i] for i in ids[idx : idx + width]}
            atomic_json(directory / "inflight.json", {"phase": tag, "ids": list(batch)})
            pb.measure(batch, rounds=rounds, checkpoint=saved)
            if any(i not in rows_by_id for i in batch):
                raise RuntimeError("Measurement engine skipped a trial")
            (directory / "inflight.json").unlink(missing_ok=True)
        return {
            i: r
            for i, r in rows_by_id.items()
            if r["status"] == "ok" and i not in rejected
        }

    def load_plan(tag, factory):
        return [config_class(**v) for v in snapshot(directory, tag, factory)]

    def ranked(scores):
        return [
            config_class(**json.loads(i))
            for i in sorted(scores, key=lambda i: scores[i]["score_us"])
        ]

    confirm_phase = "confirm"
    extra = {}
    if args.challenge:
        protocol = {
            "driver_sha256": sha256(Path(__file__)),
            "screen_seed": 8519,
            "confirmation_seeds": [197, 20261204],
        }
        protocol_path = directory / "challenge-protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError(
                f"Challenger protocol mismatch in {directory}. Use a fresh run directory."
            )
        atomic_json(protocol_path, protocol)
        baseline = first_winner(directory)
        if not (directory / "first-winner.json").exists():
            atomic_json(directory / "first-winner.json", baseline)
        leader = config_class(**baseline["config"])
        seen = {
            event["id"]
            for event in rows
            if event["phase"] in ("strategy", "refine", "refine2")
        }
        challengers = load_plan(
            "challenge",
            lambda: challenge_candidates(candidate_api, directory, shape, leader, seen),
        )
        scores = phase("challenge", challengers, problem, args.screen_rounds)
        finalists = load_plan(
            "challenge-finalists",
            lambda: list(
                dict.fromkeys(
                    [incumbent, leader, *ranked(scores)[: max(1, args.finalists - 1)]]
                )
            ),
        )
        confirm_phase = "challenge-confirm"
        extra = {
            "confirmation_phase": confirm_phase,
            "challenge_protocol": protocol,
            "first_pass_config": baseline["config"],
            "first_pass_score_us": baseline["score_us"],
            "challenge_screened": len(scores),
        }
        screened = baseline["screened"] + len(scores)
    else:
        initial = load_plan(
            "strategy",
            lambda: strategy_candidates(
                candidate_api,
                shape,
                incumbent,
                warm_starts(),
                cu_count=props.multi_processor_count,
                limit=args.explore,
            ),
        )
        assert incumbent in initial
        scores = phase("strategy", initial, problem, args.screen_rounds)
        if not scores:
            raise RuntimeError(f"No passing strategies for {shape}")

        refined = load_plan(
            "refine",
            lambda: refine_candidates(
                candidate_api,
                shape,
                ranked(scores),
                seen=initial,
                cu_count=props.multi_processor_count,
                limit=args.refine,
            ),
        )
        scores.update(phase("refine", refined, problem, args.screen_rounds))
        # A new neighborhood gets a second refinement when its center beats all initial geometries.
        if ranked(scores)[0] in refined:
            second = load_plan(
                "refine2",
                lambda: refine_candidates(
                    candidate_api,
                    shape,
                    ranked(scores),
                    seen=[*initial, *refined],
                    cu_count=props.multi_processor_count,
                    limit=max(8, args.refine // 2),
                ),
            )
            scores.update(phase("refine2", second, problem, args.screen_rounds))
        finalists = load_plan(
            "finalists",
            lambda: list(dict.fromkeys([incumbent, *ranked(scores)[: args.finalists]])),
        )
        screened = len(scores)
    del problem
    lesson["_workspace_for"].cache_clear()
    torch.cuda.empty_cache()
    # Keeping finalists in one batch where memory permits pairs their samples.
    confirmations = []
    for seed in (197, 20261204):
        pb = engine.problem(shape, *qs, seed=seed)
        passed = phase(f"{confirm_phase}-{seed}", finalists, pb, args.confirm_rounds)
        confirmations.append(passed)
        if seed == 197:
            del pb
            lesson["_workspace_for"].cache_clear()
            torch.cuda.empty_cache()
    winners = {}
    for i in confirmations[0].keys() & confirmations[1].keys():
        hot = [x for group in confirmations for x in group[i]["hot_us"]]
        cold = [x for group in confirmations for x in group[i]["evicted_us"]]
        a, b = statistics.median(hot), statistics.median(cold)
        winners[i] = {"hot_us": a, "evicted_us": b, "score_us": math.sqrt(a * b)}
    if not winners:
        raise RuntimeError(f"No confirmed config for {shape}")
    for best in sorted(winners, key=lambda i: winners[i]["score_us"]):
        chosen = config_class(**json.loads(best))
        try:
            verification = pb.verify(chosen)
        except AssertionError as error:
            record(
                directory,
                phase="challenge-full_reference"
                if args.challenge
                else "full_reference",
                id=best,
                row={"status": "incorrect", "detail": str(error)},
            )
            del winners[best]
            continue
        break
    else:
        raise RuntimeError(f"All confirmed configs failed full reference for {shape}")
    atomic_json(
        directory / "winner.json",
        {
            "shape": shape,
            "projection": name,
            "config": asdict(chosen),
            **winners[best],
            "incumbent_config": asdict(incumbent),
            "incumbent": winners.get(key(incumbent)),
            "folded": pb.folded,
            "screened": screened,
            **extra,
            "confirmed": len(winners),
            "verification": verification,
            "finalists": [
                {"config": json.loads(i), **winners[i]}
                for i in sorted(winners, key=lambda i: winners[i]["score_us"])
            ],
        },
    )
    print(name, m, round(winners[best]["score_us"], 2), flush=True)


def supervise(args, seeds):
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    errors = []
    settings = experiment_settings(args)
    weight_hashes = {}
    names = SHARDS[args.shard] if args.projection is None else (args.projection,)
    if args.challenge:
        for name in names:
            missing = [
                m
                for m in seeds[name]
                if not (args.run_dir / name / str(m) / "winner.json").is_file()
            ]
            if missing:
                raise ValueError(
                    f"Finish the first pass for {name} before --challenge: missing {missing}"
                )
    for m in M_ORDER:
        for name in names:
            if m not in seeds[name] or (args.m and m not in args.m):
                continue
            directory = args.run_dir / name / str(m)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "owner.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if (directory / "winner.json").exists():
                    identity = json.loads((directory / "identity.json").read_text())
                    if name not in weight_hashes:
                        weight_hashes[name] = {
                            kind: sha256(args.weights / f"{name}.{kind}.u8")
                            for kind in ("weight", "weight_scale")
                        }
                    check = {
                        **settings,
                        "weights": weight_hashes[name],
                        "shape": [m, *PROJECTIONS[name]],
                        "projection": name,
                        "pr_seed": seeds[name][m],
                    }
                    if any(identity[k] != v for k, v in check.items()):
                        raise ValueError(
                            f"Completed shape has a different experiment identity in {directory}"
                        )
                    if (
                        not args.challenge
                        or json.loads((directory / "winner.json").read_text()).get(
                            "confirmation_phase"
                        )
                        == "challenge-confirm"
                    ):
                        continue
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--projection",
                    name,
                    "--one-m",
                    str(m),
                ]
                # On a fatal compiler or runtime error, isolate the batch and keep successful trials.
                for _ in range(12):
                    print(
                        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "working",
                        name,
                        m,
                        flush=True,
                    )
                    with (directory / "worker.log").open("ab", buffering=0) as dst:
                        try:
                            proc = subprocess.run(
                                cmd,
                                stdout=dst,
                                stderr=subprocess.STDOUT,
                                timeout=args.shape_timeout,
                                check=False,
                            )
                            rc = proc.returncode
                        except subprocess.TimeoutExpired:
                            rc = 124
                    if rc == 0:
                        break
                    inflight = directory / "inflight.json"
                    if not inflight.exists():
                        errors.append((name, m, rc))
                        break
                    state = json.loads(inflight.read_text())
                    inflight.unlink()
                    if len(state["ids"]) > 1:
                        (directory / "recover-single").touch()
                        continue
                    record(
                        directory,
                        phase="native_failure",
                        id=state["ids"][0],
                        row={"status": "crash", "returncode": rc},
                    )
                if rc != 0 and (name, m, rc) not in errors:
                    errors.append((name, m, rc))
    if errors:
        raise RuntimeError(f"Unfinished shapes: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pr-config-dir", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--projection", choices=PROJECTIONS)
    parser.add_argument("--m", type=int, nargs="+")
    parser.add_argument("--explore", type=int, default=36)
    parser.add_argument("--refine", type=int, default=24)
    parser.add_argument("--finalists", type=int, default=4)
    parser.add_argument("--screen-rounds", type=int, default=3)
    parser.add_argument("--confirm-rounds", type=int, default=11)
    parser.add_argument(
        "--challenge",
        action="store_true",
        help="After a full projection sweep, challenge each winner with high unrolls and nearby measured configs",
    )
    parser.add_argument("--shape-timeout", type=int, default=3600)
    parser.add_argument("--one-m", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(
            args.explore,
            args.finalists,
            args.screen_rounds,
            args.confirm_rounds,
            args.shape_timeout,
        )
        < 1
        or args.refine < 0
    ):
        parser.error("budgets and rounds must be positive (refine may also be zero)")
    seeds = manifest(args.pr_config_dir)
    projections = (args.projection,) if args.projection else SHARDS[args.shard]
    if args.m and not set(args.m).issubset(
        set().union(*(seeds[name] for name in projections))
    ):
        parser.error("M outside the pinned PR schedules for the selected projections")
    if args.one_m:
        run_shape(args, seeds)
    else:
        supervise(args, seeds)


if __name__ == "__main__":
    main()
