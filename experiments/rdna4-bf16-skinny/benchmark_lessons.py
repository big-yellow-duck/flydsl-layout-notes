"""Compare standalone kernels from the same [M,K] and [N,K] tensors."""

import csv
import json
import runpy
import statistics as st
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

import bench
from bench import VllmConfig, capture, set_current_vllm_config, setup
from timing import race

root = Path(__file__).resolve().parents[2] / "lessons/01-gpu-programming/13-matmul"


def lesson(name):
    return SimpleNamespace(**runpy.run_path(str(root / name / "solution.py")))


L = lesson("16-right-register-staging")
l17 = lesson("17-native-transposed-b")
l18 = lesson("18-wave-dot")

with Path(__file__).with_name("course_baseline.csv").open() as f:
    prev = {
        (int(r.pop("tp")), int(r.pop("m"))): L.Config(
            **{k: json.loads(v.lower()) for k, v in r.items()}
        )
        for r in csv.DictReader(f)
    }


def produce(tag):
    p = Path(f"{tag}-{bench.gpu}.jsonl")
    done = (
        {(r["id"], r["m"]) for r in map(json.loads, p.read_text().splitlines())}
        if p.exists()
        else set()
    )
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        evict = torch.zeros(64 * 1024 * 1024, device="cuda")
        for sid in [0, 1, 3, 56, 57, 67, 74, 88, 108, 30, 93]:
            _, n, k = bench.shapes[sid]
            w, fn = setup(sid, n, k)
            for m in [1, 4, 5, 8, 16, 32] if sid < 2 else [1, 2, 4]:
                if (sid, m) in done:
                    continue
                x = torch.randn(
                    m,
                    k,
                    device=w.device,
                    dtype=w.dtype,
                    generator=torch.Generator(device="cuda").manual_seed(
                        299173 + m + 1000 * bench.gpu
                    ),
                )
                graphs = {"vllm": capture(lambda fn=fn, x=x: fn(x))}
                if sid < 2:
                    cfg = prev[sid + 1, m]
                    graphs["l16"] = capture(
                        lambda w=w, x=x, cfg=cfg: L.matmul_bf16(
                            w, x.T.contiguous(), config=cfg
                        ).T.contiguous()
                    )
                graphs["l17"] = capture(lambda x=x, w=w: l17.matmul_bf16(x, w.T))
                if m <= 4:
                    graphs["l18"] = capture(lambda x=x, w=w: l18.matmul_bf16(x, w.T))
                errors = {}
                for it in range(2):
                    if it:
                        x.normal_()
                    ref = x.float() @ w.float().T
                    for name, (g, y) in graphs.items():
                        assert (
                            y.shape == (m, n)
                            and y.dtype == torch.bfloat16
                            and y.is_contiguous()
                        )
                        y.fill_(float("nan"))
                        g.replay()
                        err = float((y.float() - ref).norm() / ref.norm())
                        assert err < 0.003, (sid, m, name, err)
                        errors[name] = max(err, errors.get(name, 0))
                t, cold = race(graphs, evict, 40)
                print(
                    sid,
                    m,
                    [
                        (a, round(st.median(v), 2), round(st.median(cold[a]), 2))
                        for a, v in t.items()
                    ],
                    flush=True,
                )
                with p.open("a") as f:
                    print(
                        json.dumps(
                            {
                                "gpu": bench.gpu,
                                "id": sid,
                                "m": m,
                                "n": n,
                                "k": k,
                                "errors": errors,
                                "t": t,
                                "cold": cold,
                                "l16": asdict(cfg) if sid < 2 else None,
                            },
                            separators=(",", ":"),
                        ),
                        file=f,
                    )
                del graphs, ref
            del w, fn


if __name__ == "__main__":
    produce("course")
