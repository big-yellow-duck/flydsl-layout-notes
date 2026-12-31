"""Test nominated TP1 worker entries over the actual per-layer weights.

This is an additional, veto-only check. Warm and displaced controls are in the
independent confirmations. Here each graph contains the whole distinct weight
stack and each eager run times the same call sequence including dispatch.
"""

from graph_events import CLOCK, sample
import argparse, statistics, torch, time, json, itertools, random, csv
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from safetensors.torch import load_file
from integration import Dispatcher, _override
from checkpoint import loaded, roles, CAP
from common import shape, SHAPES, RUNS, ROOT
from explore import cap
from rdna_linear.ops import resolve

med = statistics.median


def summary(times, order):
    baseline, duplicate, fly = map(med, times)
    drift = abs(duplicate / baseline - 1)
    savings = []
    wins = []
    for control in (0, 1):
        pairs = [1 - b / a for a, b in zip(times[control], times[2])]
        wins.append(sum(s > 0 for s in pairs))
        savings.extend((1 - fly / med(times[control]), med(pairs)))
        for flag in (False, True):
            savings.append(
                med(
                    s
                    for s, o in zip(pairs, order)
                    if (o.index(2) < o.index(control)) == flag
                )
            )
    return dict(
        stock_us=baseline,
        duplicate_us=duplicate,
        candidate_us=fly,
        saved_pct=100 * (1 - fly / baseline),
        min_saved_pct=100 * min(savings),
        drift_pct=100 * drift,
        min_wins=min(wins),
        passed=min(wins) >= 0.75 * len(order) and min(savings) >= max(0.01, 2 * drift),
    )


def sequence(seed, rounds):
    rng = random.Random(seed)
    order = list(itertools.permutations(range(3)))
    schedule = []
    assert rounds % 6 == 0
    for _ in range(rounds // 6):
        rng.shuffle(order)
        schedule.extend(order)
    return schedule


def cases(args):
    base = ROOT / args.folder
    out = []
    for mode in args.modes:
        file = base / (("eager_" if mode == "eager" else "") + "routes.json")
        if not file.exists():
            continue
        for key, spec in json.loads(file.read_text()).items():
            m, n, k, s = map(int, key.split("/")[1:])
            sid = next((i for i, role in roles.items() if role[:3] == (n, k, s)), None)
            if sid is None or sid not in args.ids or args.ms and m not in args.ms:
                continue
            assert shape(sid) == (n, k)
            out.append((sid, m, mode, key, spec))
    return sorted(out, reverse=args.reverse)


def measure(case, ws, inputs, control, switch, evict, args):
    sid, m, mode, key, spec = case
    n, k, s, _ = roles[sid]
    shape = (m, n, k, s)
    seed = args.seed + 10000 * sid + m
    torch.manual_seed(seed)
    xs = torch.randn(len(ws), m, k, device="cuda", dtype=torch.bfloat16).unbind()
    input_name = f"{m}-{n}-{k}-{s}"
    if input_name in inputs:
        xs[0].copy_(inputs[input_name])
    op, cfg = resolve(spec)
    trial = Dispatcher(
        xs[0].device,
        control,
        {shape: (op, cfg)} if mode == "graph" else {},
        {shape: (op, cfg)} if mode == "eager" else {},
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: True,
    )
    entry = torch.ops.vllm.rocm_unquantized_gemm
    switch[0] = trial
    entry(xs[0], ws[0], None)

    def call(x, w):
        return entry(x, w, None)

    gs, ys = [], []
    if mode == "graph":
        for f in [control, control, trial]:
            switch[0] = f
            g, y = cap(call, xs, ws)
            gs.append(g)
            ys.append(y)
        assert shape in trial.captured and not trial.cold_misses
        for g in gs:
            g.replay()
    else:
        assert shape in trial.eager
    err = torch.zeros((), device="cuda")
    fp = err
    cols = torch.linspace(0, n - 1, min(32, n), device="cuda").long()
    for j, (x, w) in enumerate(zip(xs, ws)):
        if mode == "graph":
            a, b = ys[0][j], ys[-1][j]
        else:
            switch[0] = control
            a = call(x, w)
            switch[0] = trial
            b = call(x, w)
        ref = x.float() @ w.index_select(0, cols).float().T
        fp = torch.maximum(
            fp,
            (b.index_select(1, cols).float() - ref).norm()
            / ref.norm().clamp_min(1e-20),
        )
        for i in range(0, m, 512):
            base = a[i : i + 512].float()
            err = torch.maximum(
                err,
                (b[i : i + 512].float() - base).norm() / base.norm().clamp_min(1e-20),
            )
        del a, b
    assert float(err) < 0.006 and float(fp) < 0.003, (key, err, fp)
    rounds = args.rounds
    if args.adaptive:
        seconds = max(m * n * k / 12e12, n * k / 1e11) * len(ws)
        rounds = min(rounds, max(12, 6 * int(0.4 / seconds)))
    order = sequence(seed, rounds)
    times = [[], [], []]
    switch[0] = control
    for ri, permutation in enumerate([order[-1], *order]):
        for idx in permutation:
            switch[0] = trial if idx == 2 else control
            evict.sum()
            if mode == "graph":
                latency = sample(gs[idx], 1) / len(ws)
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                for x, w in zip(xs, ws):
                    call(x, w)
                torch.cuda.synchronize()
                latency = (time.perf_counter_ns() - t0) / 1000 / len(ws)
            if ri:
                times[idx].append(latency)
    switch[0] = control
    return dict(
        id=sid,
        key=key,
        m=m,
        spec=spec,
        mode=mode,
        clock=CLOCK if mode == "graph" else "host",
        seed=args.seed,
        rounds=rounds,
        actual_first_input=input_name in inputs,
        layers=len(ws),
        rel_l2_stock=float(err),
        rel_l2_fp32=float(fp),
        times=times,
        order=order,
        **summary(times, order),
    )


def run(args):
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    todo = cases(args)
    f = RUNS / (args.tag + ".jsonl")
    done = {}
    if f.exists():
        for record in map(json.loads, f.read_text().splitlines()):
            assert record["seed"] == args.seed
            done[record["mode"], record["key"]] = record["spec"]
    for _, _, mode, key, spec in todo:
        if (mode, key) in done:
            assert done[mode, key] == spec
    tasks = [task for task in todo if (task[2], task[3]) not in done]
    inputs = load_file(str(CAP / "inputs.safetensors"))
    control = rocm_unquantized_gemm_impl
    switch = [control]

    def multiplex(x, w, bias=None):
        return switch[0](x, w, bias)

    lib = _override(multiplex)
    assert lib is not None
    evict = torch.randn(24 << 20, device="cuda")
    with f.open("a") as out:
        for sid, batch in itertools.groupby(tasks, lambda t: t[0]):
            ws = loaded(sid, "cuda")
            for case in batch:
                r = measure(case, ws, inputs, control, switch, evict, args)
                print(json.dumps(r, allow_nan=False), file=out, flush=True)
                print(
                    time.strftime("%T"),
                    sid,
                    r["mode"],
                    r["key"],
                    len(ws),
                    r["rounds"],
                    *[
                        round(r[q], 3)
                        for q in ("stock_us", "candidate_us", "min_saved_pct")
                    ],
                    r["passed"],
                )
            del ws
    del lib


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--folder", default="rdna_linear")
    p.add_argument("--modes", nargs="+", default=["graph", "eager"])
    p.add_argument(
        "--ids", type=lambda x: list(map(int, x.split(","))), default=list(roles)
    )
    p.add_argument("--ms", type=lambda x: list(map(int, x.split(","))))
    p.add_argument("--seed", type=int, default=456914)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--reverse", action="store_true")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(p.parse_args())
