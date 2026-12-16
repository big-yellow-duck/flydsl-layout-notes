"""Measure single-wave graph node latency as a control for tiny projections."""

import json
from pathlib import Path
from statistics import median

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel
def _write(output: fx.Tensor):
    output[fx.thread_idx.x] = fx.Int32(1)


@flyc.jit
def _launch(output: fx.Tensor, stream: fx.Stream):
    _write(output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@torch.inference_mode()
def measure():
    output = torch.zeros(32, device="cuda", dtype=torch.int32)
    stream = fx.Stream(torch.cuda.current_stream())
    call = flyc.compile(
        _launch, flyc.from_torch_tensor(output, use_32bit_stride=True), stream
    )
    warm = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    results = {}
    for count in (128, 486, 1024):
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        for _ in range(count):
            call(output, stream)
        graph.capture_end()
        samples = []
        for i in range(20):
            torch.mm(warm, warm)
            output.zero_()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            assert (output == 1).all()
            if i >= 7:
                samples.append(start.elapsed_time(end) * 1000 / count)
        print(count, median(samples))
        results[count] = samples
    return results


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        Path(__file__).with_suffix(".json").write_text(
            json.dumps(measure(), indent=2) + "\n"
        )
