"""Check and time isolated W8A16 projection graphs on gfx1151."""

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import flydsl
import torch

from fetch import CACHE, HERE, MODELS
from workload import CASES, CONTROLS, RESULTS, digest, roof, trial_rows

BASE = CONTROLS["base"]


def load(path, tag):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


def setup():
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    gpu = torch.cuda.get_device_properties(0)
    assert gpu.gcnArchName.split(":")[0] == "gfx1151"
    return {
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
    }


def inputs(key):
    case = CASES[key]
    model = key.split(".")[0]
    root = CACHE / MODELS[model]["rev"]

    def read(name, dtype):
        path = root / name
        return torch.from_file(
            str(path), size=path.stat().st_size // dtype.itemsize, dtype=dtype
        ).cuda()

    dtype = torch.float32 if case["scale"] == "F32" else torch.bfloat16
    raw = torch.cat([read(x, torch.uint8) for x in case["weights"]]).view(
        case["n"], case["k"]
    )
    scales = torch.cat([read(x + "_scale", dtype) for x in case["weights"]]).float()
    if case["scalar"]:
        assert torch.all(scales == scales[0])
        scales = scales[:1].clone()
    assert (
        scales.numel() in (1, raw.shape[0])
        and (scales > 0).all()
        and scales.isfinite().all()
    )
    return raw, scales


def sensors():
    roots = Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*")
    for root in roots:
        if (root / "name").read_text().strip() == "amdgpu":
            fields = ("temp1_input", "freq1_input", "power1_average")
            return {
                key: int((root / key).read_text())
                for key in fields
                if (root / key).is_file()
            }
    return {}


def cool():
    # Keep thermal throttling out of the paired kernel measurements. All
    # waiting is outside the HIP events and before the warmup replays.
    start = time.monotonic()
    if sensors().get("temp1_input", 0) >= 83500:
        while sensors().get("temp1_input", 0) > 74500:
            if time.monotonic() - start > 45:
                raise RuntimeError("device remained hot for 45 s")
            time.sleep(0.2)


def measure(graphs, rounds, repeats, count, seed, telemetry=None):
    cool()
    samples = {name: [] for name in graphs}
    names = list(graphs)
    rng = random.Random(seed)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(3):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    for i in range(rounds):
        sample = sensors()
        if sample.get("temp1_input", 0) >= 86000:
            cool()
            for g in graphs.values():
                g.replay()
            torch.cuda.synchronize()
            sample = sensors()
        if telemetry is not None:
            telemetry.append(sample)
        if i % 2 == 0:
            rng.shuffle(names)
        else:
            names.reverse()
        for name in names:
            g = graphs[name]
            if len(names) > 2:
                cool()
            a.record()
            for _ in range(repeats):
                g.replay()
            b.record()
            b.synchronize()
            samples[name].append(a.elapsed_time(b) * 1000 / (count * repeats))
    return samples


def graph(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    fn()
    g.capture_end()
    return g


def batch(m, n, k, count, seed):
    torch.manual_seed(seed)
    xs = [
        torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(count)
    ]
    storage = [
        torch.full((m + 2, n), -99.0, dtype=torch.bfloat16, device="cuda") for _ in xs
    ]
    return xs, storage


def capture(mod, ws, ss, xs, storage):
    ys = [y[1:-1] for y in storage]

    def launch():
        for x, w, s, y in zip(xs, ws, ss, ys, strict=True):
            mod.matmul_fp8(x, w, s, out=y)

    return graph(launch)


def audit_misses(xs, storage, raw, scales, references, rows, all_rows, tile):
    from verify_reductions import ReductionAudit

    n, _ = raw.shape
    audit = ReductionAudit(sum(t.numel() for refs in references for t in refs))
    for i, (refs, buf, x) in enumerate(zip(references, storage, xs, strict=True)):
        full = all_rows and i == 0
        y = buf[1:-1] if full else buf[1:-1][rows]
        for j, (ref, part) in enumerate(zip(refs, y.split(512), strict=True)):
            error = (part.float() - ref).abs()
            misses = torch.nonzero(error > ref.abs() * 0.004 + 0.0001)
            if not misses.numel():
                continue
            for ids in misses.split(128):
                local, cols = ids.unbind(1)
                idx = local + 512 * j
                if not full:
                    idx = rows[idx]
                audit.add(
                    i,
                    idx,
                    cols,
                    x[idx],
                    raw[cols],
                    scales.expand(n)[cols],
                    ref[local, cols],
                    part[local, cols],
                    tile,
                )
    assert audit.flagged > 0 and audit.flagged == audit.matched
    return audit.record()


def check(graphs, xs, storage, raw, scales, all_rows=True, *, tiles=None, audits=None):
    n, _ = raw.shape
    m = xs[0].shape[0]
    # Always sample the first and last rows of each extra rotation.
    # On the validation runs check every element of the first result.
    rows = torch.linspace(0, m - 1, min(m, 5), device=raw.device).long()
    w = raw.view(torch.float8_e4m3fn).float()
    references = []
    for i, x in enumerate(xs):
        a = x if all_rows and i == 0 else x[rows]
        references.append([(part.float() @ w.T) * scales for part in a.split(512)])
    del w
    stats = {}
    for name, g in graphs.items():
        for y in storage:
            y[1:-1].fill_(float("nan"))
        g.replay()
        metrics = []
        guards = []
        for i, (refs, buf) in enumerate(zip(references, storage, strict=True)):
            guards.extend((buf[0], buf[-1]))
            y = buf[1:-1]
            if i > 0 or not all_rows:
                y = y[rows]
            for ref, c in zip(refs, y.split(512), strict=True):
                err = (c.float() - ref).abs()
                metrics.append((err / (ref.abs() * 0.004 + 0.0001)).amax())
        assert (torch.stack(guards) == -99.0).all(), "guard overwrite"
        ratio = torch.stack(metrics).max().item()
        if not ratio <= 1.0:
            if not math.isfinite(ratio) or tiles is None or audits is None:
                raise AssertionError((name, m, n, raw.shape[1], ratio))
            audits[name] = audit_misses(
                xs, storage, raw, scales, references, rows, all_rows, tiles[name]
            )
            print(
                "FP32 tolerance miss",
                name,
                m,
                n,
                raw.shape[1],
                audits[name],
                flush=True,
            )
        stats[name] = ratio
    return stats


def run_case(key, modules, args, out):
    raw, s = inputs(key)
    n, k = raw.shape
    count = max(2, math.ceil(96 * 2**20 / (n * k)))
    ss = [s.clone() for _ in range(count)]
    weights = {}
    for tag, mod in modules.items():
        if tag == "lesson":
            weights[tag] = [raw.clone() for _ in ss]
        else:
            prepare = mod.prepare_shared if tag == "shared" else mod.prepare_once
            weights[tag] = [prepare(raw) for _ in ss]
    sizes = args.ms or trial_rows(key, args.observations)
    sizes = list(sizes)
    random.Random(f"{args.seed}:{key}").shuffle(sizes)
    for m in sizes:
        path = out / f"{key}.{m}.json"
        if path.exists():
            continue
        xs, storage = batch(m, n, k, count, args.seed + m)
        graphs = {
            tag: capture(mod, weights[tag], ss, xs, storage)
            for tag, mod in modules.items()
        }
        tiles = {
            tag: modules[tag]._select_tile(m, n, k)
            if tag == "lesson"
            else ws[0].schedule(m)
            for tag, ws in weights.items()
        }
        audits = {}
        checks = check(
            graphs, xs, storage, raw, s, not args.quick, tiles=tiles, audits=audits
        )
        ideal = roof(m, n, k, s.numel())
        repeats = max(1, math.ceil(1250 / (count * ideal)))
        telemetry = []
        samples = measure(graphs, args.rounds, repeats, count, args.seed + m, telemetry)
        telemetry.append(sensors())
        configs = {tag: asdict(tile) for tag, tile in tiles.items()}
        data = {
            "key": key,
            "m": m,
            "n": n,
            "k": k,
            "telemetry": telemetry,
            "scales": s.numel(),
            "count": count,
            "repeats": repeats,
            "check": checks,
            "audits": audits,
            "roof_us": ideal,
            "configs": configs,
            "layouts": {
                tag: "rows" if tag == "lesson" else ws[0].layout
                for tag, ws in weights.items()
            },
            "samples_us": samples,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data) + "\n")
        tmp.replace(path)
        print(
            key,
            m,
            *(
                f"{name} {median(t):.2f}us {100 * ideal / median(t):.1f}%"
                for name, t in samples.items()
            ),
            flush=True,
        )
        del graphs, xs, storage


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    sizes = p.add_mutually_exclusive_group()
    sizes.add_argument("--ms", type=int, nargs="+")
    sizes.add_argument(
        "--evals",
        type=Path,
        nargs="+",
        help="Add all row counts observed by vllm_eval.py on either backend",
    )
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--seed", type=int, default=1847)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    files = CONTROLS.copy()
    if args.candidate:
        files["tuned"] = args.candidate.resolve()
    meta = {
        "device": setup(),
        "sources": {k: digest(v) for k, v in files.items()},
        "prior_policy": {
            name: digest(HERE.parent / "adaptive" / name)
            for name in ("once.py", "grouped.py")
        },
        "harness": digest(Path(__file__)),
        "verification": digest(HERE / "verify_reductions.py"),
        "models": digest(HERE / "models.json"),
        "calibration": digest(RESULTS / "calibration.json"),
        "rounds": args.rounds,
        "seed": args.seed,
        "quick": args.quick,
    }
    if args.candidate:
        meta["kernel"] = digest(HERE.parent / "adaptive/adaptive.py")
    args.observations = {}
    for path in args.evals or []:
        run = json.loads(path.read_text())
        key = next(k for k, c in MODELS.items() if c["model"] == run["model"])
        backend = run["backend"]
        assert backend in ("torch", "flydsl")
        observed = args.observations.setdefault(key, {})
        assert backend not in observed
        assert run["revision"] == MODELS[key]["rev"]
        if backend == "flydsl":
            assert run["selector"] == meta["sources"]["tuned"]
            assert run["kernel"] == meta["kernel"]
        counts = run["row_counts"]
        assert counts and all(int(m) > 0 and num > 0 for m, num in counts.items())
        observed[backend] = counts
    meta["observations"] = args.observations
    meta["workload"] = digest(HERE / "workload.py")
    meta["hashes"] = digest(HERE / "hashes.json")
    meta_file = out / "meta.json"
    if meta_file.exists():
        assert json.loads(meta_file.read_text()) == meta
    meta_file.write_text(json.dumps(meta, indent=2) + "\n")
    modules = {tag: load(file, tag) for tag, file in files.items()}
    random.Random(args.seed).shuffle(args.cases)
    for key in args.cases:
        run_case(key, modules, args, out)
