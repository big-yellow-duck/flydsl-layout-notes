"""Screen and remeasure actual post-load BF16 GEMMs in isolated HIP graphs."""

import argparse, csv, json, statistics, time
from dataclasses import asdict
from pathlib import Path
from importlib.metadata import version
import torch, vllm
from vllm.config import VllmConfig, set_current_vllm_config
from probe import control, capture
from rdna_linear.ops import KERNELS, resolve

root = Path(__file__).parent
med = statistics.median


def configs(m, n, k):
    stage = min(k & -k, 512)
    if m == 1:
        yield (
            "dot",
            dict(
                lanes=32,
                unroll=1,
                cols=4,
                waves=1,
                cache=1,
                chains=2,
                store_cache=0,
                packed=1,
            ),
        )
        yield (
            "dot",
            dict(
                lanes=16,
                unroll=2,
                cols=2,
                waves=2,
                cache=0,
                chains=1,
                store_cache=0,
                packed=1,
            ),
        )
    if m <= 4:
        yield (
            "dot",
            dict(lanes=32, unroll=2, cols=1, waves=4, cache=1, chains=1, store_cache=0),
        )
    if m <= 16:
        yield "prefetch", dict(stage_k=stage)
        yield (
            "prefetch",
            dict(stage_k=min(stage, 256), group_tile_n=16, waves_n=1, pad=-1),
        )
        if not n % 16 and stage >= 64:
            yield "local_k", dict(stage_k=min(stage, 256), waves_k=4)
    else:
        if m <= 64:
            yield (
                "prefetch",
                dict(group_tile_m=32, stage_k=min(stage, 256), right_cache_modifier=5),
            )
        yield (
            "prefetch",
            dict(
                group_tile_m=64,
                group_tile_n=64,
                stage_k=min(128, stage),
                waves_m=2,
                waves_n=2,
                pad=-1,
                schedule=1,
            ),
        )
        if m >= 64:
            yield (
                "prefetch",
                dict(
                    group_tile_m=128,
                    group_tile_n=128,
                    stage_k=min(64, stage),
                    waves_m=4,
                    waves_n=2,
                    pad=-1,
                    group_m=-4,
                ),
            )


def candidates(m, n, k):
    return [
        dict(kernel=family, **asdict(KERNELS[family][0](**params)))
        for family, params in configs(m, n, k)
    ]


def sample(g, reps):
    torch.cuda.synchronize()
    t = time.perf_counter_ns()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t) / 1000 / reps


def calibrate():
    def measure(fn):
        g, y = capture(fn)
        return med(sample(g, 4) for _ in range(11))

    a = torch.randn(2**27, device="cuda", dtype=torch.bfloat16)
    bw = 4 * a.numel() / measure(lambda: a.clone()) / 1e3
    del a
    gemms = []
    for size in [2048, 4096, 6144]:
        x = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
        y = torch.randn_like(x)
        gemms.append(2 * size**3 / measure(lambda: x @ y.T) / 1e6)
    return dict(copy_gbs=bw, gemm_tflops=gemms)


def race(m, w, fn, specs, rounds, evict, reverse):
    n, k = w.shape
    x = torch.randn(m, k, device="cuda", dtype=w.dtype)
    graphs = [capture(lambda: fn(x))]
    for spec in specs:
        op, c = resolve(spec)
        graphs.append(capture(lambda op=op, c=c: op(x, w, c)))
    x.normal_()
    cols = torch.linspace(0, n - 1, min(n, 64), device="cuda").long()
    ref = x.float() @ w.index_select(0, cols).float().T
    errors = []
    for i, (g, y) in enumerate(graphs):
        assert y.shape == (m, n) and y.dtype == w.dtype and y.is_contiguous()
        y.fill_(float("nan"))
        g.replay()
        err = float((ref - y.index_select(1, cols).float()).norm() / ref.norm())
        worst = torch.zeros((), device="cuda")
        if i:
            for j in range(0, m, 256):
                v = graphs[0][1][j : j + 256].float()
                worst = torch.maximum(
                    worst, (v - y[j : j + 256].float()).norm() / v.norm()
                )
        other = float(worst)
        if not (err < 0.003 and other < 0.006):
            raise ArithmeticError((i, m, n, k, err, other))
        errors.append([err, other])
    reps = max(1, min(32, round(300 / sample(graphs[0][0], 2))))
    cold = [[] for _ in graphs]
    hot = [[] for _ in graphs]
    order = list(range(len(graphs)))
    if reverse:
        order.reverse()
    for r in range(rounds + 2):
        for i in order:
            g = graphs[i][0]
            evict.add_(0.125)
            first = sample(g, 1)
            repeat = sample(g, reps)
            if r >= 2:
                cold[i].append(first)
                hot[i].append(repeat)
        order = order[1:] + order[:1]
    return dict(configs=specs, errors=errors, cold=cold, warm=hot, reps=reps)


def main(args):
    prop = torch.cuda.get_device_properties(0)
    arch = prop.gcnArchName.split(":")[0]
    assert arch in ("gfx1151", "gfx1100", "gfx1201")
    with open(root / "sweep_shapes.csv") as f:
        rows = list(csv.DictReader(f))
    prefix = Path(args.output)
    info = dict(
        arch=arch,
        device=str(prop),
        torch=torch.__version__,
        vllm=vllm.__version__,
        flydsl=version("flydsl"),
        **vars(args),
    )
    info.update(calibrate())
    print(info)
    prefix.with_suffix(".json").write_text(json.dumps(info, indent=2))
    job = prefix.with_suffix(".jsonl")
    plan = json.load(open(args.plan)) if args.plan else None
    done = set()
    if job.exists():
        for line in job.read_text().splitlines():
            q = json.loads(line)
            done.add((q["id"], q["m"]))
    evict = torch.zeros(64 * 1024 * 1024, device="cuda")
    priority = [
        109,
        110,
        24,
        126,
        125,
        129,
        122,
        141,
        145,
        133,
        32,
        155,
        120,
        4,
        128,
        5,
        0,
        1,
    ]
    ids = list(dict.fromkeys(priority + list(range(109, 161)) + list(range(109))))
    if args.ids:
        ids = list(map(int, args.ids.split(",")))
    if args.plan:
        ids.reverse()
    with job.open("a") as f:
        for sid in ids:
            if sid % args.parts != args.part:
                continue
            n, k = int(rows[sid]["n"]), int(rows[sid]["k"])
            tasks = []
            for m in map(int, args.ms.split(",")):
                if (sid, m) in done:
                    continue
                specs = (
                    plan.get(f"{sid}/{m}") if plan is not None else candidates(m, n, k)
                )
                if specs:
                    tasks.append((m, specs))
            if not tasks:
                continue
            torch.manual_seed(args.seed + sid)
            w, fn = control(n, k)
            print("shape", sid, n, k, w.stride(), time.strftime("%H:%M:%S"))
            for m, specs in tasks:
                torch.manual_seed(args.seed + sid * 10000 + m)
                result = race(
                    m, w, fn, specs, args.rounds, evict, args.plan is not None
                )
                rec = dict(
                    arch=arch, id=sid, m=m, n=n, k=k, stride=w.stride(0), **result
                )
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
            del fn, w


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--seed", type=int, default=48033)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--ms", default="1,2,4,8")
    parser.add_argument("--ids")
    parser.add_argument("--plan")
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        main(parser.parse_args())
