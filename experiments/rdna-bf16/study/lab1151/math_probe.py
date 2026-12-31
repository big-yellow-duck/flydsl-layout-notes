"""Exercise alternative soft caps inside real FP32 projections, including tiny logits.

The ramp test constructs a FP32 sequence as three BF16 components so the
reference includes exactly the same matrix reduction as each candidate.
Each timing compares a single schedule with three FP32 epilogues.
"""

import argparse, json, statistics, random
from pathlib import Path
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from cap_math import setup
from fp32_head.bench import prepare, sample
from fp32_head.ops import resolve as raw
from fp32_head.search import SIZES
from integration.bench_heads import ORDERS

VERSIONS = (0, 1, 2)
LAB = Path(__file__).resolve().parent


def launches(cfg, resolve):
    f, c = raw(dict(cfg, kernel="head_wmma"))
    ops = [(f, c)]
    ops.extend(resolve(dict(cfg, epilogue=i)) for i in VERSIONS)
    return [lambda x, w, op=op, c=c: op(x, w, c) for op, c in ops]


def verify(inputs, weights, funcs, tag):
    exact = funcs[0](inputs, weights)
    ref = exact.div(30.0).tanh_().mul_(30.0)
    data = []
    for i, fn in enumerate(funcs[1:]):
        got = fn(inputs, weights)
        err = (got - ref).abs()
        changed = int((got.argmax(1) != ref.argmax(1)).sum())
        record = dict(
            test=tag,
            epilogue=VERSIONS[i],
            max_abs=float(err.max()),
            relative_l2=float(err.norm() / ref.norm()),
            changed=changed,
        )
        assert record["max_abs"] < 1e-4 and 0 <= record["relative_l2"] <= 1, (
            tag,
            i,
            record,
        )
        if VERSIONS[i] != 1 and tag != "linear":
            assert record["relative_l2"] < 2e-5, record
        if tag == "linear":
            first = got[0]
            record["lower"] = int((first[1:] < first[:-1]).sum())
            record["max_decrease"] = max(0.0, float((first[:-1] - first[1:]).max()))
            record["symmetry_abs"] = float((first + first.flip(0)).abs().max())
        data.append(record)
        del got, err
    return data


def sweep(key, cfg, resolve):
    _, m, n, k, s = key.split("/")
    m, n, k = map(int, (m, n, k))
    assert k == int(s)
    funcs = launches(cfg, resolve)
    a = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    a[:, :3] = 1
    w = a.new_zeros(n, k)
    data = []
    for name, vals in [
        ("linear", torch.linspace(-228.0, 228.0, n, device="cuda")),
        ("tiny", torch.linspace(-1e-5, 1e-5, n, device="cuda")),
        ("cutoff", torch.linspace(3.749, 3.751, n, device="cuda")),
        ("saturated", torch.linspace(-3000.0, 3000.0, n, device="cuda")),
    ]:
        for col in range(3):
            w[:, col] = vals
            vals = vals - w[:, col]
        data += verify(a, w, funcs, name)
    print(
        "ramp",
        key,
        [(q["test"], q["epilogue"], q["max_abs"], q["relative_l2"]) for q in data],
    )
    return data


def benchmark(key, cfg, resolve, w, seed, rounds):
    m = int(key.split("/")[1])
    funcs = launches(cfg, resolve)
    x = w.new_empty(m, w.size(1))
    data = []
    for scale in (0.01, 1.0, 30.0, 300.0):
        x.normal_(std=scale)
        data += verify(x, w, funcs, str(scale))
    order = list(ORDERS) * (rounds // 6)
    random.Random(seed + m).shuffle(order)
    samples = [[], [], []]
    for r, perm in enumerate(order):
        x.normal_()
        for idx in perm:
            samples[idx].append(sample(lambda: funcs[idx + 1](x, w)))
    med = list(map(statistics.median, samples))
    print(
        key,
        [round(t, 2) for t in med],
        [round(100 * (1 - t / med[0]), 2) for t in med[1:]],
    )
    return dict(key=key, config=cfg, data=data, order=order, samples=samples, us=med)


def run(a):
    assert a.rounds % 6 == 0
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    folder = LAB.parent / ("lab" + arch[3:])
    specs = json.loads(
        (a.plan or folder / "rdna_linear/capped_eager_routes.json").read_text()
    )
    resolve = setup()
    key = next(
        k
        for k in specs
        if k.endswith("/201024/2304/2304") and int(k.split("/")[1]) <= 128
    )
    ramp = sweep(key, specs[key], resolve)
    a.out.with_suffix(".ramp.json").write_text(json.dumps(ramp, indent=2))
    with a.out.open("x") as f:
        for sid, (n, k) in SIZES.items():
            head, _, _ = prepare(sid, a.seed)
            for key, cfg in specs.items():
                if not key.endswith(f"/{n}/{k}/{k}"):
                    continue
                row = benchmark(key, cfg, resolve, head.weight, a.seed, a.rounds)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
            del head


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=117525)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--plan", type=Path)
    p.add_argument("--stable", action="store_true")
    a = p.parse_args()
    if a.stable:
        VERSIONS = (0, 3, 4)
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        run(a)
