"""Screen persistent weight layouts, then validate frozen choices against lesson 03."""

import argparse
import hashlib
import json
import random
import runpy
from dataclasses import replace
from functools import partial
from statistics import median

import flydsl
import torch
from adaptive import NESTED, Prepared, matmul_fp8, prepare
from bench import HERE, REVISION, ROTATION, SNAPSHOT, activations, capture, projection
from benchmark import elapsed
from replay import ORIGINAL
from standalone import PROTOCOL_M, PROTOCOL_WEIGHTS, compare

CANDIDATE = HERE / "adaptive-repack" / "solution.py"
RESULTS = HERE / "results" / "once"
EXTRA = (4, 12, 24, 48, 96, 192, 384, 768, 2048)
ALL_M = tuple(sorted((*PROTOCOL_M, *EXTRA)))
ADDITIONAL = {
    "k": ("k", 5120),
    "z": ("z", 5120),
    "k64": ("out", 4864),
    "edge": ("k", 1552),
}
ADDITIONAL_M = (1, 32, 256)
LAYOUTS = (
    "rows",
    "strip",
    "32x64",
    "32x512",
    "64x512",
    "4x128",
    "8x64",
    "8x128",
    "16x64",
    "16x256",
    "16x512",
)
TRAIN = (881,)
SCREEN_TEST = (2203, 5021, 7867)
TEST = (2861, 5507, 9133)


class OncePrepared(Prepared):
    """A single immutable layout with the large WMMA tile tuned for this reader."""

    def schedule(self, m):
        tile = super().schedule(m)
        if tile.name == "tall":
            return replace(tile, lds_mode="swizzle", stagger_k=64)
        return tile


def pack_once(b, layout):
    w = prepare(b, layout)
    return OncePrepared(w.data, w.n, w.k, w.layout)


def measure(graphs, rounds, seed, replays):
    rng = random.Random(seed)
    times = {name: [] for name in graphs}
    order = list(graphs)
    for i in range(rounds):
        if i % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        for name in order:
            times[name].append(elapsed(graphs[name], replays))
    return times


def evaluate(weights, paths, m, validate, tests=None, seeds=TEST):
    n, k = weights[0][0].shape
    seeds = seeds if validate else TRAIN
    rounds = 11 if validate else 6
    replays = (3 if m <= 64 else 2 if m <= 256 else 1) if validate else 1
    xs = [activations(m, k, seeds[0] + i) for i in range(ROTATION)]
    storage = [
        torch.full((m + 2, n), -99.0, device="cuda", dtype=torch.bfloat16) for _ in xs
    ]
    outputs = [s[1:-1] for s in storage]
    graphs = {
        name: capture(
            [
                partial(fn, x, w, s, out=y)
                for x, w, (_, s), y in zip(xs, ws, weights, outputs, strict=True)
            ]
        )
        for name, (fn, ws) in paths.items()
    }
    samples = []
    for seed in seeds:
        for i, x in enumerate(xs):
            x.copy_(activations(m, k, seed + i))
        refs = [
            (x.float() @ b.float().T) * s for x, (b, s) in zip(xs, weights, strict=True)
        ]

        def check(factor, refs=refs):
            for name, graph in graphs.items():
                for y in outputs:
                    y.fill_(float("nan"))
                graph.replay()
                for y, r, buf in zip(outputs, refs, storage, strict=True):
                    torch.testing.assert_close(
                        y.float(),
                        r * factor,
                        rtol=0.004,
                        atol=0.0001,
                        msg=lambda desc, name=name: f"{name} {desc}",
                    )
                    assert (buf[[0, -1]] == -99).all().item()

        check(1.0)
        if validate and seed == seeds[0]:
            # Probe each distinct captured weight buffer, then the shared scales.
            inputs = (
                w if isinstance(w, torch.Tensor) else w.data
                for _, ws in paths.values()
                for w in ws
            )
            buffers = {b.data_ptr(): b.view(torch.uint8) for b in inputs}.values()
            for b in buffers:
                b.bitwise_xor_(128)
            try:
                check(-1.0)
            finally:
                for b in buffers:
                    b.bitwise_xor_(128)
            for _, scale in weights:
                scale.mul_(0.5)
            try:
                check(0.5)
            finally:
                for _, scale in weights:
                    scale.mul_(2.0)
            check(1.0)
        samples.append(measure(graphs, rounds, seed, replays))
    us = {v: median(t for sample in samples for t in sample[v]) for v in graphs}
    record = {"us": us, "samples_us": samples, "replays": replays}
    if validate and tests is not None:
        record["comparison"] = compare(samples, "03", "adaptive", tests)
    return record


def run(key, mode):
    validate = mode in ("validate", "additional", "eight")
    source, width = ADDITIONAL.get(key, (key, None))
    weights = [projection(source, SNAPSHOT, i) for i in range(ROTATION)]
    sizes = ALL_M if validate else PROTOCOL_M
    tests = len(ALL_M) * len(PROTOCOL_WEIGHTS)
    if width is not None:
        weights = [(b[:, :width].contiguous(), s) for b, s in weights]
        sizes = ADDITIONAL_M
        tests = len(ADDITIONAL_M) * len(ADDITIONAL)

    n, k = weights[0][0].shape

    def pack(v):
        return [prepare(b, v) for b, _ in weights]

    paths = {"03": (ORIGINAL, [b for b, _ in weights])}
    if validate:
        if mode == "eight":
            frozen = [pack_once(b, "8x512") for b, _ in weights]
            paths["adaptive"] = (matmul_fp8, frozen)
        else:
            candidate = runpy.run_path(str(CANDIDATE))
            frozen = [candidate["prepare_once"](b) for b, _ in weights]
            paths["adaptive"] = (candidate["matmul_fp8"], frozen)
        pointers = [w.data.data_ptr() for w in frozen]
        for w, (b, _) in zip(frozen, weights, strict=True):
            assert w.data.nbytes == b.nbytes
            restored = w.data.transpose(1, 2).reshape(n, k)
            assert torch.equal(restored, b.view(torch.uint8))
    elif mode == "short":
        sizes = (1, 8, 12, 16, 32, 64, 256)
        for v in ("4x256", "8x256", "4x512", "8x512", "16x512"):
            paths[v] = (matmul_fp8, [pack_once(b, v) for b, _ in weights])
    elif mode == "nested":
        for v in ("16x64", "32x64", "16x512", "32x512", "64x512", *NESTED):
            paths[v] = (matmul_fp8, [pack_once(b, v) for b, _ in weights])
    else:
        paths.update({v: (matmul_fp8, pack(v)) for v in LAYOUTS})
    seeds = SCREEN_TEST if mode == "eight" else TEST
    record = {
        "shape": [n, k],
        "seeds": seeds if validate else TRAIN,
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "revision": REVISION,
        "rotation": ROTATION,
        "layouts": {v: ws[0].layout for v, (_, ws) in paths.items() if v != "03"},
        "cases": {},
    }
    name = "test" if mode in ("validate", "additional") else mode
    if validate:
        source_file = HERE / "adaptive.py" if mode == "eight" else CANDIDATE
        record["candidate_sha256"] = hashlib.sha256(
            source_file.read_bytes()
        ).hexdigest()
        record["bytes_per_layer"] = frozen[0].data.nbytes
        record["tests"] = tests
    for m in sizes:
        row = evaluate(weights, paths, m, validate, tests, seeds)
        if validate:
            assert [w.data.data_ptr() for w in frozen] == pointers
            row["tile"] = vars(frozen[0].schedule(m))
        record["cases"][m] = row
        u = row["us"]
        print(
            key,
            m,
            round(u["03"], 1),
            {v: round(u["03"] / t, 3) for v, t in u.items() if v != "03"},
            row.get("comparison", {}).get("win"),
            flush=True,
        )
    (RESULTS / f"{key}-{name}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    parser.set_defaults(mode="screen")
    for name in ("validate", "nested", "additional", "short", "eight"):
        mode.add_argument(f"--{name}", dest="mode", action="store_const", const=name)
    parser.add_argument(
        "--cases", nargs="+", choices=PROTOCOL_WEIGHTS, default=list(PROTOCOL_WEIGHTS)
    )
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for key in ADDITIONAL if args.mode == "additional" else args.cases:
        run(key, args.mode)
