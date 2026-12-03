"""GPU graph measurements shared by the attention benchmarks."""

import importlib.metadata
import importlib.util
import random
import statistics
import sys
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

ROOT = Path(__file__).resolve().parent


@flyc.kernel
def _map_decode_slots_impl(
    lengths: fx.Tensor,
    table: fx.Tensor,
    slots: fx.Tensor,
    positions: fx.Tensor,
    conv_table: fx.Tensor,
    conv_slots: fx.Tensor,
    B: fx.Constexpr,
    PAGE: fx.Constexpr,
    CONV_PAGE: fx.Constexpr,
):
    request = fx.block_idx.x * 32 + fx.thread_idx.x
    if request < B:
        position = lengths[request] - 1
        cache_slot = fx.Int64(-1)
        convolution_slot = fx.Int64(-1)
        if position >= 0:
            physical_page = table[request, position // PAGE].to(fx.Int64)
            cache_slot = physical_page * PAGE + position % PAGE
            if fx.const_expr(CONV_PAGE > 0):
                conv_page = conv_table[request, position // CONV_PAGE].to(fx.Int64)
                convolution_slot = conv_page * CONV_PAGE + position % CONV_PAGE
        slots[request] = cache_slot
        if fx.const_expr(CONV_PAGE > 0):
            positions[request] = position
            conv_slots[request] = convolution_slot


@flyc.jit
def _launch_map_decode_slots_impl(
    lengths: fx.Tensor,
    table: fx.Tensor,
    slots: fx.Tensor,
    positions: fx.Tensor,
    conv_table: fx.Tensor,
    conv_slots: fx.Tensor,
    B: fx.Constexpr,
    PAGE: fx.Constexpr,
    CONV_PAGE: fx.Constexpr,
    stream: fx.Stream,
):
    _map_decode_slots_impl(
        lengths, table, slots, positions, conv_table, conv_slots, B, PAGE, CONV_PAGE
    ).launch(grid=((B + 31) // 32, 1, 1), block=(32, 1, 1), stream=stream)


def map_decode_slots(lengths, table, page_size, slots, *, convolution=None):
    """Translate the current token once per replay from its logical page and row."""
    positions, conv_table, conv_slots, conv_page = (
        (lengths, table, slots, 0) if convolution is None else convolution
    )
    stream = fx.Stream(torch.cuda.current_stream(lengths.device))
    _launch_map_decode_slots_impl(
        lengths,
        table,
        slots,
        positions,
        conv_table,
        conv_slots,
        lengths.numel(),
        page_size,
        conv_page,
        stream,
    )


def load_source(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_lesson(folder):
    return load_source(folder, ROOT / folder / "solution.py")


def graph_for(launch, nodes):
    """Compile the complete operation before graph capture."""
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            launch()
    return graph


def measure_graphs(graphs, *, nodes, rounds, replays, seed):
    """Measure only GPU graph replay after all candidates have compiled."""
    rng = random.Random(seed)
    samples = {name: [] for name in graphs}
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for graph in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    for _ in range(rounds):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            graph = graphs[name]
            graph.replay()
            begin.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            us = begin.elapsed_time(end) * 1000 / (nodes * replays)
            if us <= 0:
                raise RuntimeError(f"GPU event timing unavailable for {name}")
            samples[name].append(round(us, 4))
    return {
        name: {"median_us": statistics.median(times), "samples_us": times}
        for name, times in samples.items()
    }


def device_info():
    properties = torch.cuda.get_device_properties(0)
    info = {
        "gpu": properties.name,
        "arch": properties.gcnArchName,
        "hip": torch.version.hip,
        "torch": torch.__version__,
        "flydsl": importlib.metadata.version("flydsl"),
        "timer": "GPU events around graph replay",
    }
    for package in ("vllm", "amd-aiter", "triton"):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return info
