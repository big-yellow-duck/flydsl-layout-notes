"""Replay the same Qwen4-35B-A3B-NVFP4 requests in-process for ROCm tracing."""

import contextlib
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import torch
from request_ids import public_ids

from vllm import SamplingParams
from model_factory import build
from vllm.sampling_params import RequestOutputKind

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
use_extension = os.getenv("ENABLE_SELECTOR") == "1"
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")


@contextlib.contextmanager
def region(name):
    torch.cuda.synchronize()
    roctx.roctxProfilerResume(0)
    roctx.roctxRangePushA(name.encode())
    start = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        roctx.roctxRangePop()
        roctx.roctxProfilerPause(0)
        print(f"REGION {name} {elapsed:.6f}s", flush=True)


def main(cases=None, max_num_seqs=8):
    t0 = time.perf_counter()
    llm = build(use_extension, max_num_seqs=max_num_seqs)
    torch.cuda.synchronize()
    startup = time.perf_counter() - t0
    memory = []

    def usage(stage):
        # Count the PyTorch allocator only. Avoid system-wide snapshots of
        # UMA memory, where checkpoint file cache contributes to the totals.
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        data = {
            k: stats[k]
            for k in (
                "allocated_bytes.all.current",
                "allocated_bytes.all.peak",
                "reserved_bytes.all.current",
                "reserved_bytes.all.peak",
                "num_ooms",
                "num_alloc_retries",
            )
        }
        assert data["allocated_bytes.all.current"] > 0 and data["num_ooms"] == 0
        memory.append(dict(stage=stage, **data))

    usage("loaded")
    engine = llm.llm_engine
    print("MODE", engine.vllm_config.compilation_config.cudagraph_mode, flush=True)

    def state(tag):
        if use_extension:
            result = llm.collective_rpc("rdna_dispatch_state")
            (out / f"dispatch_{tag}.json").write_text(json.dumps(result, indent=2))
            print("RDNA", tag, result, flush=True)
            assert result[0].get("vllm"), "Missing ROCm override"

    state("loaded")

    def run(b, n, measure, tag):
        assert llm.reset_prefix_cache()
        prompts = [
            dict(
                prompt_token_ids=[
                    (101 + i * 197 + r * 7) % 18000 + 32 for r in range(n)
                ]
            )
            for i in range(b)
        ]
        params = SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=18 if measure else 6,
            output_kind=RequestOutputKind.FINAL_ONLY,
            detokenize=False,
        )
        ids = public_ids(engine, llm.enqueue(prompts, params, use_tqdm=False))
        responses = {}

        def step():
            for resp in engine.step():
                if resp.finished:
                    responses[resp.request_id] = list(resp.outputs[0].token_ids)

        if measure:
            with region(f"prefill_{tag}"):
                step()
            for _ in range(4):
                step()
            with region(f"decode_{tag}"):
                for _ in range(5):
                    step()
                    if os.getenv("SYNC_PROFILING_STEPS"):
                        # Only for the independent API audit. Keep consecutive
                        # graph executions from overlapping in the profiler.
                        torch.cuda.synchronize()
        while engine.has_unfinished_requests():
            step()
        assert len(ids) == len(responses) and all(
            len(x) == params.max_tokens for x in responses.values()
        )
        if measure:
            (out / f"{tag}.json").write_text(json.dumps([responses[i] for i in ids]))
        if measure:
            usage(tag)
        print("DONE", tag, measure, flush=True)

    for b, n in cases or [
        (1, 512),
        (2, 512),
        (4, 512),
        (8, 512),
        (1, 2048),
        (1, 16),
        (1, 8192),
    ]:
        for measure in (False, True):
            run(b, n, measure, f"b{b}_n{n}")
    state("done")
    capture = engine.vllm_config.compilation_config
    (out / "allocator.json").write_text(
        json.dumps(
            dict(
                selector=use_extension,
                max_num_seqs=max_num_seqs,
                startup_s=startup,
                cudagraph_mode=str(capture.cudagraph_mode),
                sizes=list(capture.cudagraph_capture_sizes or []),
                memory=memory,
            ),
            indent=2,
        )
        + "\n"
    )
    engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
