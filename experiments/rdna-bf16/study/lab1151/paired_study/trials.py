"""Replay two independent controls and a staged paired graph on gfx1151.

Layer rotations use real TP1 checkpoint operands or rank-local views derived
from those weights. The same tensor pitch, input and post-capture mutations
apply to all methods. Only graph replays sit inside the HIP event intervals.
"""

import argparse
import hashlib
import itertools
import json
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import torch
from lab1100.capture_stack import shard
from lab1100.pair_plan import PAIRS
from lab1151.paired_study.prepare import prepare
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config

import graph_events
from checkpoint import loaded

LAB = Path(__file__).resolve().parents[1]
R = LAB / "runs"
F = R / "dec31_pairs"
sys.path.insert(0, str(LAB.parent / "lab1100"))
import pair_bench

sys.path.pop(0)

capture = pair_bench.capture
pair_bench.sample = graph_events.sample
pair_bench.prepare = prepare


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(output, props):
    # Refuse to measure from a checkout whose packaged kernels have changed.
    root = LAB.parent
    bundle = F / "base.zip"
    with ZipFile(bundle) as z:
        for name in z.namelist():
            if "/rdna_linear/" in name and name.endswith(".py"):
                path = root / name.removeprefix("rdna-bf16/")
                assert path.read_bytes() == z.read(name), path
    sources = [
        LAB / "graph_events.py",
        LAB / "checkpoint.py",
        LAB / "real_roles.py",
        LAB / "rdna_linear/hybrid_pair.py",
        LAB / "paired_study/interleave.py",
        LAB / "paired_study/split_order.py",
        *[LAB / "paired_study" / f"{n}.py" for n in ("trials", "prepare", "waves")],
        *[
            root / "lab1100" / f"{n}.py"
            for n in (
                "pair_plan",
                "pair_bench",
                "capture_stack",
                "baseline",
                "probe",
                "telemetry",
                "tune",
            )
        ],
    ]
    record = {
        "device": str(props),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "clock": graph_events.CLOCK,
        "base_sha256": file_hash(bundle),
        "sources": {str(path.relative_to(root)): file_hash(path) for path in sources},
    }
    path = output.with_suffix(".sources.json")
    body = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == body
    else:
        with path.open("x") as out:
            out.write(body)
    return file_hash(path)


class Weights:
    def __init__(self, family, rank):
        self.rank = rank
        report = R / "dec31/bf16/capture.jsonl"
        cfg, *rows = map(json.loads, report.read_text().splitlines())
        assert cfg["kv"] == "bfloat16" and cfg["dtype"] == "torch.bfloat16"
        assert cfg["model"] == "00b1f612ea8c24739c2fc38d010d92ce54349e22"
        self.snapshots = {r["m"]: r for r in rows if "pairs" in r["sha256"]}
        self.family = family
        self.ids = [i for i in range(40) if (i % 4 == 3) == (family == "qsa")]
        self.sources = (109, 115) if family == "gdn" else (110, 116)
        self.matrices = [loaded(sid, "cuda") for sid in self.sources]
        idx = torch.arange(96, device="cuda")
        self.samples = (
            torch.stack(
                [
                    w[(idx * 107 + 5) % len(w), (idx * 307 + 71) % w.size(1)]
                    for layer in zip(*self.matrices, strict=True)
                    for w in layer
                ]
            )
            .reshape(len(self.ids), 2, -1)
            .cpu()
        )

    def __call__(self, shape, layers):
        m, n, b, k, *_ = shape
        assert (n, b) in PAIRS[self.family] and len(layers) == len(self.ids)
        path = R / "dec31/bf16/pairs" / f"{m}.safetensors"
        snapshot = self.snapshots[m]
        assert snapshot["qsa_bf16"][str(m)] == 10
        assert file_hash(path) == snapshot["sha256"]["pairs"]
        data = load_file(str(path))
        assert data[self.family].shape == (len(self.ids), m, k)
        assert data[self.family].dtype == torch.bfloat16
        assert torch.equal(
            data["samples"].reshape(40, 3, -1)[self.ids, :2], self.samples
        )
        tp2 = n < 9000
        for i, ((x, q, aux), *_) in enumerate(layers):
            x.copy_(data[self.family][i])
            for w, sid, matrices in zip(
                (q, aux), self.sources, self.matrices, strict=True
            ):
                source = matrices[i]
                if tp2:
                    source = shard(source, sid, self.rank)
                assert w.shape == source.shape
                w.copy_(source)
        return {
            "source": str(path.relative_to(R)),
            "sha256": snapshot["sha256"]["pairs"],
            "tp": 2 if tp2 else 1,
            "rank": self.rank if tp2 else None,
        }


def delta(lhs, rhs):
    # Compare all bits, including signs of zeros, separately for both projections.
    return torch.stack(
        [
            torch.stack(
                [
                    (p[j].view(torch.int16) != q[j].view(torch.int16)).sum()
                    for p, q in zip(lhs, rhs, strict=True)
                ]
            ).sum()
            for j in range(2)
        ]
    ).tolist()


def trial(args, key, specs, routes, evict, weights):
    saved = []
    live = []
    meta = {}

    def save_graph(fn):
        result = capture(fn)
        saved.append(result)
        return result

    def fill(shape, layers):
        live.extend(layers)
        if weights is not None:
            meta.update(weights(shape, layers))

    args.fill = fill
    pair_bench.capture = save_graph
    try:
        row = pair_bench.measure(args, key, specs, routes, evict)
    finally:
        pair_bench.capture = capture
        del args.fill
    assert len(live) == args.layers and len(saved) == len(specs) + 3
    if len(specs) == 1:
        assert sorted(map(tuple, row["orders"])) == sorted(
            list(itertools.permutations(range(4))) * (args.rounds // 24)
        )
    ref = saved[0][1]
    trial_bits, replay_bits = [], []
    for graph, outputs in saved:
        trial_bits.append(delta(outputs, ref))
        # Poison both outputs and require every element to be overwritten again.
        copy = [tuple(v.clone() for v in pair) for pair in outputs]
        for pair in outputs:
            for v in pair:
                v.fill_(float("nan"))
        graph.replay()
        replay_bits.append(delta(copy, outputs))
    assert trial_bits[1] == [0, 0], (key, "stock repeat mismatch", trial_bits[1])
    assert not any(map(any, replay_bits)), (key, "unstable replay", replay_bits)
    return dict(
        clock=graph_events.CLOCK,
        weights=meta,
        bits=trial_bits,
        repeat_bits=replay_bits,
        **row,
    )


def run(args):
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == "gfx1151"
    thermal = pair_bench.Telemetry(props)
    routes = json.loads(args.routes.read_text())
    plans = json.loads(args.plan.read_text())
    assert plans and all(k.startswith("gfx1151/") for k in plans)
    assert args.rounds % 24 == 0 or all(len(v) > 1 for v in plans.values())
    evict = torch.zeros(64 << 20, device="cuda")
    seen = set()
    evidence = {
        "plan_hash": file_hash(args.plan),
        "routes_hash": file_hash(args.routes),
        "sources_hash": provenance(args.out, props),
        "rank": args.rank,
        "rounds": args.rounds,
        "seed": args.seed,
        "reverse": args.reverse,
    }
    if args.out.is_file():
        for row in map(json.loads, args.out.read_text().splitlines()):
            assert all(row[name] == value for name, value in evidence.items())
            assert row["specs"] == plans[row["key"]]
            assert row["key"] not in seen
            seen.add(row["key"])
    groups = ["gdn", "qsa"] if not args.reverse else ["qsa", "gdn"]
    with args.out.open("a") as out:
        for family in groups:
            keys = [
                key
                for key in plans
                if key not in seen
                and tuple(map(int, key.split("/")[2:4])) in PAIRS[family]
            ]
            if not keys:
                continue
            weights = Weights(family, args.rank) if args.rank is not None else None
            args.layers = len(weights.ids) if weights else 1
            for key in sorted(keys, reverse=args.reverse):
                temp = thermal.check()
                data = trial(args, key, plans[key], routes, evict, weights)
                data.update(evidence, thermal=temp, chunk=0)
                print(json.dumps(data, allow_nan=False), file=out, flush=True)
                seen.add(key)
                print(key, args.layers, len(plans[key]), data["bits"][-1], flush=True)
            del weights
    assert seen == plans.keys()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument(
        "--second", type=Path, help="A second screening pass in this process"
    )
    args = parser.parse_args()
    args.aa = True
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        run(args)
        if args.second:
            assert args.rank is None and args.rounds < 24 and not args.reverse
            args.out = args.second
            args.seed += 130061
            args.reverse = True
            run(args)


if __name__ == "__main__":
    main()
