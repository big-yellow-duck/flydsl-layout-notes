"""Direct graph comparisons of previous dot-lab winners and frozen HC nominees.

This study only nominates candidates. Its third arm is the previous fused
kernel, so these files are never inputs to HC route publication.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from hc_gated.plans import parse
from hc_gated.review import comparison, pass_stats, save

LAB = Path(__file__).resolve().parent
STUDY = LAB / "runs/dec31_hc"
DOT = LAB.parent / "hc_gated/dot_lab"


def prepare(path):
    current = json.loads((STUDY / "initial/graph_plan.json").read_text())
    winners = json.loads((DOT / "gpu_up_pass.json").read_text())
    waves = json.loads((DOT / "waves_final_pass.json").read_text())
    assert not winners.keys() & waves.keys()
    winners.update(waves)
    result = {
        k: {"previous": current[k], "candidate": v}
        for k, v in winners.items()
        if current[k] != v
    }
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        save(path, result)


def run(plan, output, seed, reverse):
    import torch
    from hc_gated import bench, dot, split, subwave, wmma
    from hc_gated.dot_lab import shared, stream
    from lab1151 import graph_events
    from safetensors.torch import load_file
    from vllm.config import VllmConfig, set_current_vllm_config

    def candidate(spec):
        name = spec["kernel"]
        if name not in ("stream", "shared"):
            return bench.fused(spec)
        module = shared if name == "shared" else stream
        cfg = getattr(module, name.title() + "Config")(
            **{k: v for k, v in spec.items() if k != "kernel"}
        )
        assert cfg.silu
        return lambda a, b, x: module.matmul(a, b, x, cfg)

    digest = hashlib.sha256(plan.read_bytes())
    for module in (graph_events, bench, dot, split, subwave, wmma, shared, stream):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    bench.sample = graph_events.sample
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    torch.manual_seed(seed)
    inputs = LAB / "runs/dec31/bf16/hc"
    pairs = json.loads(plan.read_bytes())
    for m in sorted({parse(key)[1] for key in pairs}):
        digest.update((inputs / f"{m}.safetensors").read_bytes())
    with (
        output.open("x") as fp,
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
    ):
        weights = bench.load_weights(Path(os.environ["MODEL_PATH"]))
        evict = torch.ones(64 << 20, device="cuda")
        for key in sorted(pairs, key=parse, reverse=reverse):
            arch, m, pitch = parse(key)
            assert arch == "gfx1151" and m not in (1, 2, 4)
            pair = pairs[key]
            stock = bench.isolated(arch, m, None)
            methods = (
                stock,
                stock,
                bench.fused(pair["previous"]),
                candidate(pair["candidate"]),
            )
            count = 80 if pitch == 272 else 1
            full = bench.operands(m, pitch, count, weights, inputs)
            gold = load_file(str(inputs / f"{m}.safetensors"))["y"]
            single = (37 if reverse else 0) if pitch == 272 else 80
            groups = [(full[single : single + 1] if pitch == 272 else full, [single])]
            if pitch == 272:
                groups.append((full, list(range(80))))
            for group, ids in reversed(groups) if reverse else groups:
                graphs = [bench.capture(fn, group) for fn in methods]
                errors = bench.check(group, graphs, True, False)
                ref = gold[ids].cuda().float()
                norms = ref.norm(dim=(1, 2)).clamp_min(1e-30)
                captured = [
                    float(
                        ((torch.stack(ys).float() - ref).norm(dim=(1, 2)) / norms).max()
                    )
                    for _, ys in graphs
                ]
                assert all(0 <= x < 0.006 for x in captured)
                stats = bench.trial(
                    graphs, 24, seed + m * 97 + len(ids), evict, len(ids)
                )
                row = dict(
                    key=key,
                    seed=seed,
                    reverse=reverse,
                    clock=graph_events.CLOCK,
                    source_sha=digest.hexdigest(),
                    rounds=24,
                    aa=True,
                    layers=len(ids),
                    ids=ids,
                    rotate=len(ids) > 1,
                    previous=pair["previous"],
                    specs=[pair["candidate"]],
                    errors=errors,
                    captured=captured,
                    **stats,
                )
                print(json.dumps(row, allow_nan=False), file=fp, flush=True)
                print(key, len(ids), max(captured), flush=True)
                del graphs


def report(plan):
    results = []
    nominate = {}
    proposals = json.loads(plan.read_text())
    runs = []
    for i in range(2):
        sessions = list(
            map(json.loads, (plan.parent / f"direct{i}.jsonl").read_text().splitlines())
        )
        by_case = {(r["key"], r["layers"]): r for r in sessions}
        assert len(by_case) == len(sessions)
        assert set(by_case) == {
            (key, n)
            for key in proposals
            for n in ((1, 80) if parse(key)[2] == 272 else (1,))
        }
        runs.append(by_case)
    for key, pair in proposals.items():
        _, m, pitch = parse(key)
        passed = True
        for layers in (1, 80) if pitch == 272 else (1,):
            rows = [s[key, layers] for s in runs]
            assert rows[0]["source_sha"] == rows[1]["source_sha"]
            assert rows[0]["seed"] != rows[1]["seed"]
            for i, r in enumerate(rows):
                assert r["reverse"] == bool(i)
                assert r["clock"] == "hip_event_per_replay"
                assert (
                    r["specs"] == [pair["candidate"]]
                    and r["previous"] == pair["previous"]
                )
                assert all(0 <= v < 0.006 for e in r["errors"] for v in e)
                assert all(0 <= v < 0.006 for v in r["captured"])
                expected = (
                    list(range(80))
                    if layers == 80
                    else [37 * i if pitch == 272 else 80]
                )
                assert r["ids"] == expected
            checks = [pass_stats(r) for r in rows]
            for mode in checks[0]:
                records = [check[mode] for check in checks]
                gains = [comparison(r, mode, 3, 2) for r in rows]
                ok = all(r["passed"] and r["min_saved_pct"] >= 2 for r in records)
                passed &= ok
                results.append(
                    {
                        "m": m,
                        "pitch": pitch,
                        "mode": mode,
                        "previous": pair["previous"]["kernel"],
                        "candidate": pair["candidate"]["kernel"],
                        "previous_us": mean(r["independent_us"] for r in records),
                        "candidate_us": mean(r["trial_us"] for r in records),
                        "vs_previous_min_pct": 100 * min(g[0] for g in gains),
                        "vs_previous_min_wins": min(g[1] for g in gains),
                        "vs_previous_weak_order_pct": 100 * min(g[2] for g in gains),
                        "min_saved_pct": min(r["min_saved_pct"] for r in records),
                        "max_drift_pct": max(r["drift_pct"] for r in records),
                        "max_error": max(max(r["captured"]) for r in rows),
                        "passed": ok,
                    }
                )
        if passed:
            nominate[key] = pair["candidate"]
    with (plan.parent / "direct.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    save(plan.parent / "nominees.json", nominate)
    print("Direct winners", list(nominate))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "forward", "reverse", "report"))
    ap.add_argument("--plan", type=Path, default=STUDY / "dot/plan.json")
    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args.plan)
    elif args.action == "report":
        report(args.plan)
    else:
        index = int(args.action == "reverse")
        run(
            args.plan,
            args.plan.parent / f"direct{index}.jsonl",
            (5727391, 7637827)[index],
            bool(index),
        )
