"""Tune prepared NVFP4 forward graphs against the installed lesson 05 schedules."""

import argparse
import gzip
import hashlib
import json
import random
import runpy
import statistics
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark import NV, decoder, fmt, graph, prep_time, tuned
from tune_lds import MODES, choices, key, ranked, write_report
from tune_lds import module as lds

LESSON = NV / "06-repacked-weights"
module = runpy.run_path(str(LESSON / "solution.py"))
Config = module["Config"]
TABLE = LESSON / "tuned-fixed-scale-gfx1151.json"
OLD_TABLE = LESSON / "tuned-gfx1151.json"
RESULTS = Path(__file__).with_name("lesson06-retune.json.gz")
SEEDS = {
    "screen": [1013],
    "refine": [1019],
    "select": [1021, 1031],
    "verify": [1033, 1039],
}


def repacked_config(fields):
    # The repacked kernel stages B through LDS.
    geometry = dict(fields)
    geometry.pop("right_in_registers", None)
    return Config(**geometry)


def candidates(phase, case, shape, old):
    m, _, _ = shape
    options = {repacked_config(asdict(cfg)) for cfg in choices(phase, case, shape, old)}
    control = repacked_config(asdict(lds["default_config"](shape)))
    options.update(replace(control, b_lds_mode=mode) for mode in MODES)
    if phase == "screen":
        for width, depth, wm, wn, split in (
            (32, 32, 1, 1, 4),
            (64, 16, 1, 2, 4),
            (64, 32, 1, 2, 2),
            (64, 32, 2, 2, 2),
            (128, 32, 1, 2, 1),
            (128, 64, 2, 4, 1),
        ):
            cfg = replace(
                old,
                group_tile_m=min(max(m, 16), 256),
                group_tile_n=width,
                stage_k=depth,
                waves_per_group_m=wm,
                waves_per_group_n=wn,
                split_k=split,
            )
            options.update(replace(cfg, b_lds_mode=mode) for mode in MODES)
    return options


def run(args):
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    layout = (
        "channel pairs" if args.channel_screen else "K64 tiles and fixed-scale palette"
    )
    if args.results.exists():
        with gzip.open(args.results, "rt") as f:
            report = json.load(f)
    else:
        report = {
            "previous": json.loads(OLD_TABLE.read_text()),
            "checkpoint_sha256": checkpoint_hash,
            "torch": str(torch.__version__),
            "hip": torch.version.hip,
            "flydsl": version("flydsl"),
            "layout": layout,
            "cases": {},
            "lesson05": json.loads(
                (NV / "05-lds-bank-conflicts/tuned-gfx1151.json").read_text()
            ),
            "gpu": torch.cuda.get_device_properties(0).gcnArchName,
            "seeds": SEEDS,
        }
    if report["layout"] != layout:
        raise ValueError("results file belongs to a different prepared layout")
    if report["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("different checkpoint from the search")
    if args.phase == "verify" and report["selected"] != json.loads(TABLE.read_text()):
        raise ValueError("installed fixed-scale settings differ from search")
    if args.phase == "install":
        table = {}
        for name, old in report["lesson05"].items():
            data = report["cases"][name]["select"]
            incumbent = Config(**old).name
            winner = incumbent
            for candidate in ranked(data):
                ratios = [
                    statistics.median(
                        a / b for a, b in zip(trial[0], base[0], strict=True)
                    )
                    for trial, base in zip(
                        data[candidate]["rounds"],
                        data[incumbent]["rounds"],
                        strict=True,
                    )
                ]
                if max(ratios) < 1 and statistics.geometric_mean(ratios) < 0.99:
                    winner = candidate
                    break
            table[name] = data[winner]["config"]
        tmp = TABLE.with_suffix(".tmp")
        tmp.write_text(json.dumps(table, indent=2) + "\n")
        tmp.replace(TABLE)
        report["selected"] = table
        write_report(args.results, report)
        return
    if report["lesson05"] != json.loads(
        (NV / "05-lds-bank-conflicts/tuned-gfx1151.json").read_text()
    ):
        raise ValueError("Lesson 05 defaults differ from the timing control")
    repack = module["repack_nvfp4_weights"]
    for projection in ("down", "gate"):
        w, s, divisor = fmt["checkpoint_inputs"](
            args.checkpoint, f"model.language_model.layers.0.mlp.{projection}_proj"
        )
        n, half = w.shape
        k = half * 2
        prepare = (
            partial(repack, w, s)
            if args.channel_screen
            else partial(repack, w, s, divisor, scale_is_divisor=True)
        )
        prepared = prepare()
        previous = repack(w, s) if args.phase == "verify" else None
        dense = fmt["reference"](decoder, w, s, divisor, k, True)
        if args.phase == "verify" and projection not in report.setdefault(
            "preparation_ms", {}
        ):
            report["preparation_ms"][projection] = prep_time(prepare)
        for m in (
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
            if args.phase == "verify"
            else (32, 64, 1, 16, 128, 256, 512)
        ):
            shape = (m, n, k)
            if args.shape and key(shape) != args.shape:
                continue
            if tuned["select_config"](shape) is None:
                continue
            case = report["cases"].setdefault(key(shape), {})
            if args.phase in case:
                continue
            old = Config(**report["previous"][key((16 if 1 < m < 16 else m, n, k))])
            incumbent = (
                old
                if args.channel_screen
                else repacked_config(report["lesson05"][key((16 if 1 < m < 16 else m, n, k))])
            )
            faces = {}
            for cfg in (
                []
                if args.phase == "verify"
                else candidates(args.phase, case, shape, incumbent)
            ):
                try:
                    module["validate_config"](
                        cfg
                        if args.channel_screen
                        else module["TiledConfig"](**asdict(cfg)),
                        shape,
                    )
                except ValueError:
                    continue
                faces[cfg.name] = cfg
            rows = {}
            for seed in SEEDS[args.phase]:
                torch.manual_seed(seed + m)
                a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                expected = torch.mm(a, dense.T)
                storage = torch.full((m * n + 16,), -99, device="cuda", dtype=a.dtype)
                out, guard = storage[:-16].view(m, n), storage[-16:]
                kw = {"scale_is_divisor": True, "out": out}
                fwd = partial(
                    module["matmul_nvfp4_repacked"],
                    a,
                    prepared,
                    divisor if args.channel_screen else None,
                    out=out,
                    scale_is_divisor=args.channel_screen,
                )
                control = partial(
                    lds["matmul_nvfp4_padded_lds"], a, w, s, divisor, **kw
                )
                launches = {
                    name: partial(fwd, config=cfg)
                    for name, cfg in sorted(faces.items())
                }
                if args.phase == "verify":
                    launches = {
                        "previous": partial(
                            module["matmul_nvfp4_repacked"],
                            a,
                            previous,
                            divisor,
                            **kw,
                            config=old,
                        ),
                        "installed": fwd,
                        "at_05_schedule": partial(fwd, config=incumbent),
                    }

                    def from_checkpoint(a=a, w=w, s=s, divisor=divisor, kw=kw):
                        return module["matmul_nvfp4_repacked"](
                            a,
                            repack(w, s, divisor, scale_is_divisor=True),
                            out=kw["out"],
                        )

                    launches["with_repack"] = from_checkpoint
                names = list(launches)
                random.Random(seed + m).shuffle(names)
                group_size = 6 if args.phase in ("screen", "refine") else len(names)
                for i in range(0, len(names), group_size):
                    group = names[i : i + group_size]
                    events, graphs = {}, {}
                    for name, launch in (
                        {"05": control} | {q: launches[q] for q in group}
                    ).items():
                        events[name] = graph["graph_timing_events"]()
                        flip = (
                            w
                            if name in ("05", "with_repack")
                            else previous.packed
                            if name == "previous"
                            else prepared.packed
                        )
                        try:
                            graphs[name] = graph["capture"](
                                launch,
                                partial(flip.bitwise_xor_, 0x88),
                                out,
                                guard,
                                expected,
                                1,
                                events=events[name],
                            )
                        except AssertionError as error:
                            if name == "05" or args.phase == "verify":
                                raise
                            case.setdefault("rejected", {})[name] = str(error)
                            print("rejected", projection, m, name, flush=True)
                    group = [
                        name
                        for name in group
                        if name in graphs and name not in case.get("rejected", {})
                    ]
                    if not group:
                        continue
                    batches, replays = (
                        (3, 2)
                        if group_size == 6 and args.phase in ("screen", "refine")
                        else (11, 5)
                        if args.phase == "verify"
                        else (7, 4)
                    )
                    for _ in range(3):
                        for g in graphs.values():
                            g.replay()
                    torch.cuda.synchronize()
                    _, samples, _ = graph["measure"](
                        graphs, 1, batches, replays, seed + m + i, events=events
                    )
                    for name in group:
                        row = rows.setdefault(name, {"rounds": []})
                        if name in faces:
                            row["config"] = asdict(faces[name])
                        row["rounds"].append([samples[name], samples["05"]])
                    del graphs, events
            for name in case.get("rejected", {}):
                rows.pop(name, None)
            for row in rows.values():
                row["ratio"] = statistics.geometric_mean(
                    statistics.median(a / b for a, b in zip(x, y, strict=True))
                    for x, y in row["rounds"]
                )
            case[args.phase] = rows
            write_report(args.results, report)
            print(
                args.phase,
                projection,
                m,
                len(rows),
                ranked(rows)[0],
                round(rows[ranked(rows)[0]]["ratio"], 3),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*SEEDS, "install"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--shape", help="limit timing to one M,N,K case")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument(
        "--channel-screen",
        action="store_true",
        help="screen or refine the original variable-scale layout, with a separate --results file",
    )
    with torch.inference_mode():
        args = parser.parse_args()
        if args.channel_screen and (
            args.phase not in ("screen", "refine") or args.results == RESULTS
        ):
            parser.error(
                "--channel-screen requires screen/refine and a distinct --results path"
            )
        run(args)
