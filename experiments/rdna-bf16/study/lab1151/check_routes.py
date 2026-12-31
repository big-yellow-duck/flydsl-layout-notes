"""Exercise the actual selector, exact shapes, fresh pointers and streams on gfx1151.

All normal worker tables are checked unless --sample is specified. Padding is
filled with NaNs. A graph-only case must capture the selected kernel. An eager
case must really call the selected operator instead of taking the fallback.
"""

import argparse, json, itertools, random
from collections import Counter
from pathlib import Path
import torch
from integration import RDNAWorker, select_config, logits_fp32, logits_capped
from integration.smoke import dispatch_vllm, functional_linear, sink_mm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from common import RUNS

CALLS = {
    "vllm": dispatch_vllm,
    "functional": functional_linear,
    "mm": sink_mm,
    "logits": logits_fp32,
    "capped": logits_capped,
}


def test_case(d, mode, shape, x, w, context, run):
    m, n, k, s = shape
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream(device=d.device)
    old = d.graph if mode == "graph" else d.eager
    original = old[shape]
    op, cfg = original
    called = []

    def audited(a, b, c):
        called.append(
            (
                torch.cuda.is_current_stream_capturing(),
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return op(a, b, c)

    if hasattr(op, "_rdna_checked"):

        def checked(a, b, c, actual_shape):
            assert actual_shape == shape
            called.append(
                (
                    torch.cuda.is_current_stream_capturing(),
                    torch.cuda.current_stream().cuda_stream,
                )
            )
            return op._rdna_checked(a, b, c, actual_shape)

        audited._rdna_checked = checked

    old[shape] = (audited, cfg)
    try:
        stream.wait_stream(current)
        with torch.cuda.stream(stream), override_forward_context(context):
            _ = run(x, w)
        current.wait_stream(stream)
        if mode == "graph":
            assert shape in d.ready
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph, stream=stream),
                override_forward_context(context),
            ):
                y = run(x, w)
            assert (True, stream.cuda_stream) in called
            assert shape in d.captured and shape not in d.cold_misses
            x.normal_()
            w[0].normal_()
            y.fill_(float("nan"))
            graph.replay()
        else:
            assert (False, stream.cuda_stream) in called
            # Force a new storage address and issue on a different stream.
            x = x.clone().normal_()
            w[0].normal_()
            y = run(x, w)
            assert called[-1] == (False, current.cuda_stream)
        base = d.fallback(x, w, None)
        dtype = torch.float32 if run in (logits_fp32, logits_capped) else x.dtype
        assert y.shape == (m, n) and y.dtype == dtype and y.is_contiguous()
        errors = []
        for j in range(0, m, 256):
            a, b = base[j : j + 256].float(), y[j : j + 256].float()
            errors.append((a - b).norm() / a.norm())
        err = float(torch.stack(errors).max())
        assert err < (2e-5 if run in (logits_fp32, logits_capped) else 0.006), (
            mode,
            shape,
            err,
        )
        return err
    finally:
        old[shape] = original


def run(args):
    worker = RDNAWorker()
    worker.device = torch.device("cuda", 0)
    worker.vllm_config = VllmConfig()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    with set_current_vllm_config(worker.vllm_config):
        worker.init_worker_extension()
        assert worker.rdna_dispatch_state()
        context = create_forward_context({}, worker.vllm_config)
        jobs = []
        summary = Counter()
        for source, d in worker._rdna_dispatch.items():
            if source in ("gdn_pair", "qsa_pair"):
                continue  # two-output path is exercised by integration.gdn_smoke
            for mode, table in (("graph", d.graph), ("eager", d.eager)):
                for shape, (_, cfg) in tuple(table.items()):
                    key = select_config(
                        "gfx1151", *shape, source=source, eager=mode == "eager"
                    )
                    assert key and not select_config(
                        "gfx1151",
                        *shape[:3],
                        shape[3] + 1,
                        source=source,
                        eager=mode == "eager",
                    )
                    m, n, k, s = shape
                    jobs.append((n, k, s, m, source, mode, shape, key))
        assert jobs
        if args.sample:
            sample = {}
            for job in jobs:
                n, k, s, m, source, mode, shape, spec = job
                cls = (
                    source,
                    mode,
                    spec["kernel"],
                    s != k,
                    n % 16 == 0,
                    m > 128,
                    n * s > 2**30,
                )
                if cls not in sample or n * m < sample[cls][0] * sample[cls][3]:
                    sample[cls] = job
            jobs = list(sample.values())
        try:
            with (RUNS / (args.tag + ".jsonl")).open("w") as f:
                for (n, k, s), group in itertools.groupby(
                    sorted(jobs), key=lambda a: a[:3]
                ):
                    # Inkling query, key and value use slices of the merged
                    # parameter. Check a nonzero aligned storage offset too.
                    w = torch.full(
                        (n + 2, s),
                        float("nan"),
                        device=worker.device,
                        dtype=torch.bfloat16,
                    )[1:-1, :k].normal_()
                    for _, _, _, m, source, mode, shape, spec in group:
                        x = torch.randn(m + 1, k, dtype=w.dtype, device=worker.device)[
                            1:
                        ]
                        err = test_case(
                            worker._rdna_dispatch[source],
                            mode,
                            shape,
                            x,
                            w,
                            context,
                            CALLS[source],
                        )
                        summary[(mode, source, spec["kernel"])] += 1
                        print(
                            json.dumps(
                                dict(
                                    mode=mode,
                                    source=source,
                                    key="gfx1151/" + "/".join(map(str, shape)),
                                    spec=spec,
                                    rel_l2=err,
                                ),
                                allow_nan=False,
                            ),
                            file=f,
                            flush=True,
                        )
                    del w
            print(len(jobs), summary)
            assert all(not t["missed"] for t in worker.rdna_dispatch_state().values())
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--sample", action="store_true")
    torch.manual_seed(419003)
    with torch.inference_mode():
        run(p.parse_args())
