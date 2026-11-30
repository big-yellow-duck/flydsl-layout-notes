"""Timing protocol for experiment launch factories with persistent workspaces."""

import ctypes
import hashlib
import inspect
import platform
import socket
import statistics
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import version

import torch

torch.set_num_threads(1)  # Keep CPU reference checks from occupying APU cores.

MATCH_LIMIT = 1.05
WIN_LIMIT = 0.95


def configure(here, module, build, shape):
    global HERE, MODULE, BUILD, SHAPE
    HERE = here
    MODULE = module
    BUILD = build
    SHAPE = shape


def environment():
    return {
        "hostname": socket.gethostname(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "architecture": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "kernel": platform.release(),
        "shape_MNK": SHAPE,
        "inputs": "row-major BF16 A/B; no packing; FP32 accumulation; BF16 output",
        "output": "same preallocated GPU output and trailing sentinels for both implementations",
        "timing": "synchronized host clock; graph replay or direct launch recorded per measurement; not device-only",
        "cpu_reference_threads": torch.get_num_threads(),
        "kernel_build_sha256": hashlib.sha256(
            inspect.getsource(inspect.unwrap(BUILD)).encode()
        ).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("solution.py", "tune.py")
        },
    }


def inputs(seed, trace=False):
    m, n, k = SHAPE
    if trace:
        a_cpu = ((torch.arange(m * k).reshape(m, k) % 5) - 2).to(torch.bfloat16)
        b_cpu = ((torch.arange(k * n).reshape(k, n) % 7) - 3).to(torch.bfloat16)
    else:
        generator = torch.Generator().manual_seed(seed)
        a_cpu = torch.randn(m, k, generator=generator).to(torch.bfloat16)
        b_cpu = torch.randn(k, n, generator=generator).to(torch.bfloat16)
    expected = (a_cpu.float() @ b_cpu.float()).to(torch.bfloat16)
    storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
    return a_cpu.cuda(), b_cpu.cuda(), storage, expected


def validate(launch, data, trace=False):
    a, b, storage, expected = data
    out = storage[:-16].view(SHAPE[0], SHAPE[1])
    out.fill_(float("nan"))
    launch(a, b, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        out.cpu(),
        expected,
        rtol=0 if trace else 0.016,
        atol=0.001 if trace else 0.03125,
    )
    assert torch.all(storage[-16:] == -99).item(), "Output sentinel changed"
    if hasattr(launch, "workspace"):
        MODULE["check_workspace"](launch)


def timed_batch(launch, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        launch()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / repeats


@lru_cache(None)
def hip_runtime():
    runtime = ctypes.CDLL("libamdhip64.so")
    runtime.hipGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    runtime.hipGraphNodeGetType.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    return runtime


def graph_nodes(graph):
    runtime = hip_runtime()
    count = ctypes.c_size_t()
    handle = ctypes.c_void_p(graph.raw_cuda_graph())
    status = runtime.hipGraphGetNodes(handle, None, ctypes.byref(count))
    if status:
        raise RuntimeError(f"hipGraphGetNodes failed: {status}")
    nodes = (ctypes.c_void_p * count.value)()
    status = runtime.hipGraphGetNodes(handle, nodes, ctypes.byref(count))
    if status:
        raise RuntimeError(f"hipGraphGetNodes failed: {status}")
    types = []
    for node in nodes:
        kind = ctypes.c_int()
        status = runtime.hipGraphNodeGetType(node, ctypes.byref(kind))
        if status:
            raise RuntimeError(f"hipGraphNodeGetType failed: {status}")
        types.append(kind.value)
    return {"nodes": count.value, "kernel_nodes": types.count(0)}


def capture(launch, data, operations=32):
    a, b, storage, expected = data
    out = storage[:-16].view(SHAPE[0], SHAPE[1])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            launch(a, b, out, stream=stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(operations):
            launch(a, b, out, stream=stream)
    metadata = graph_nodes(graph)
    if metadata["kernel_nodes"] < operations:
        raise RuntimeError(f"Incomplete graph capture: {metadata}")
    graph.instantiate()
    # Prove replay consumes changed inputs, rather than captured values or an empty graph.
    a.mul_(-1)
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), -expected, rtol=0.016, atol=0.03125)
    assert torch.all(storage[-16:] == -99).item(), "Graph sentinel changed"
    a.mul_(-1)
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0.016, atol=0.03125)
    assert torch.all(storage[-16:] == -99).item(), "Graph sentinel changed"
    if hasattr(launch, "workspace"):
        MODULE["check_workspace"](launch)
    return graph, {
        **metadata,
        "matmuls_per_replay": operations,
        "mutated_input_replay": "passed",
        "nan_output_and_sentinels": "passed",
    }


def paired_measure(kernel, baseline, data, batches, repeats, order_seed, timing):
    a, b, storage, _ = data
    out = storage[:-16].view(SHAPE[0], SHAPE[1])
    graph_metadata = {}
    graphs = []
    if timing == "graph-host":
        launches = {}
        for name, launch in (("kernel", kernel), ("torch", baseline)):
            graph, metadata = capture(launch, data)
            if name == "kernel" and (
                metadata["kernel_nodes"] != 32 or metadata["nodes"] != 32
            ):
                raise RuntimeError(
                    f"Expected exactly one kernel and no clear/reduction per matmul: {metadata}"
                )
            graphs.append(graph)
            launches[name] = graph.replay
            graph_metadata[name] = metadata
        operations = 32
    else:
        launches = {
            "kernel": lambda: kernel(a, b, out),
            "torch": lambda: baseline(a, b, out),
        }
        operations = 1
    for launch in launches.values():
        for _ in range(5):
            launch()
    torch.cuda.synchronize()
    samples = {"kernel": [], "torch": []}
    orders = []
    for batch in range(batches):
        order = (
            ["kernel", "torch"]
            if (batch + order_seed) % 2 == 0
            else ["torch", "kernel"]
        )
        orders.append(order)
        for name in order:
            samples[name].append(timed_batch(launches[name], repeats) / operations)
    ratios = [a / b for a, b in zip(samples["kernel"], samples["torch"], strict=True)]
    return {
        "kernel_ms": statistics.median(samples["kernel"]),
        "torch_ms": statistics.median(samples["torch"]),
        "paired_ratio": statistics.median(ratios),
        "samples_ms": samples,
        "paired_ratios": ratios,
        "orders": orders,
        "batches": batches,
        "repeats": repeats,
        "warmups": 5,
        "timing": timing,
        "graph_metadata": graph_metadata,
    }


def torch_launch(a, b, out, stream=None):
    torch.matmul(a, b, out=out)


def launch_for(config):
    return MODULE["launch_for"](config, SHAPE)


def verify(config, seeds, timing):
    print("LOCKED", config.name, file=sys.stderr, flush=True)
    correctness = MODULE["solve"](config, SHAPE)
    launch = launch_for(config)
    rounds = []
    for seed in seeds:
        data = inputs(seed)
        validate(launch, data)
        validate(torch_launch, data)
        for repetition in range(3):
            row = {
                "seed": seed,
                "round": repetition,
                **paired_measure(
                    launch,
                    torch_launch,
                    data,
                    7,
                    20 if timing == "graph-host" else 50,
                    seed + repetition,
                    timing,
                ),
            }
            MODULE["check_workspace"](launch)
            rounds.append(row)
            print(
                "HELDOUT",
                seed,
                repetition,
                round(row["paired_ratio"], 4),
                file=sys.stderr,
                flush=True,
            )
    worst = max(row["paired_ratio"] for row in rounds)
    return {
        "kind": "locked_heldout_verification",
        "environment": environment(),
        "config": asdict(config),
        "name": config.name,
        "correctness": correctness,
        "selection": "config locked before these held-out inputs and timings",
        "seeds": seeds,
        "rounds": rounds,
        "worst_round_paired_ratio": worst,
        "thresholds": {
            "win": "every round ratio < 0.95",
            "match": "every round ratio <= 1.05",
        },
        "performance_status": "win"
        if worst < WIN_LIMIT
        else "match"
        if worst <= MATCH_LIMIT
        else "slower",
        "median_kernel_ms": statistics.median(row["kernel_ms"] for row in rounds),
        "median_torch_ms": statistics.median(row["torch_ms"] for row in rounds),
        "note": "Warm, preallocated buffers and persistent workspace; synchronized host batches; timing mode recorded",
    }


def compare(config, shape, timing="graph-host", launch_factory=None):
    global SHAPE
    SHAPE = tuple(shape)
    launch = (
        launch_for(config) if launch_factory is None else launch_factory(config, SHAPE)
    )
    data = inputs(13)
    validate(launch, data)
    validate(torch_launch, data)
    return paired_measure(launch, torch_launch, data, 7, 10, 0, timing)
