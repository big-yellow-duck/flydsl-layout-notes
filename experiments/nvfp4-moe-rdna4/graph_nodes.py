"""Compare per-call selector traces with HIP graph nodes on the matched draws."""

import argparse
import ctypes
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path

import torch
from common import (
    MOE,
    RESULTS,
    SHAPES,
    append,
    device,
    digest,
    error,
    lesson,
    matched_inputs,
)
from compare import reference
from launches import verify
from tune import rows

# hipGraphNodeType in the ROCm 7 hip_runtime_api.h shipped in the environment.
NODE_TYPES = ("kernel", "memcpy", "memset", "host", "graph", "empty", "wait", "record")


@cache
def hip_api():
    library = ctypes.CDLL("libamdhip64.so.7")
    ptr = ctypes.c_void_p
    get_nodes = library.hipGraphGetNodes
    get_nodes.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ctypes.c_size_t)]
    get_nodes.restype = ctypes.c_int
    get_type = library.hipGraphNodeGetType
    get_type.argtypes = [ptr, ctypes.POINTER(ctypes.c_int)]
    get_type.restype = ctypes.c_int
    return get_nodes, get_type


def node_counts(graph):
    """Inspect one live graph. Graph node enumeration need not follow launch order."""
    get_nodes, get_type = hip_api()
    raw = graph.raw_cuda_graph()
    if not raw:
        raise RuntimeError("Expected a live graph captured with keep_graph=True")
    length = ctypes.c_size_t()
    if get_nodes(raw, None, ctypes.byref(length)) or not length.value:
        raise RuntimeError("Could not query the number of graph nodes")
    nodes = (ctypes.c_void_p * length.value)()
    if get_nodes(raw, nodes, ctypes.byref(length)) or length.value != len(nodes):
        raise RuntimeError("Could not enumerate the graph nodes")
    counts = Counter()
    for node in nodes:
        kind = ctypes.c_int()
        if get_type(node, ctypes.byref(kind)) or not 0 <= kind.value < len(NODE_TYPES):
            raise RuntimeError("Unrecognized HIP graph node")
        counts[NODE_TYPES[kind.value]] += 1
    return dict(sorted(counts.items()))


def check_count(order, counts):
    # Each entry describes one submitted operation. A count clear can
    # lower to either an additional fill kernel or a HIP memset.
    assert set(counts) <= {"kernel", "memset", "empty", "wait", "record"}
    assert all(isinstance(n, int) and n > 0 for n in counts.values())
    assert counts.get("memset", 0) <= order.count("clear")
    assert len(order) == counts["kernel"] + counts.get("memset", 0), (order, counts)


def checked(path, selector, expected_device):
    """Match every graph to the selector, activation and submission order."""
    data = rows(path)
    header = next(data)
    assert header["device"] == expected_device
    assert header["selector"] == digest(selector.__file__)
    assert header["trace"] == digest(Path(__file__).with_name("launches.py"))
    assert header["driver"] == digest(__file__)
    traces = {}
    verify(selector, traces)
    result = {}
    for row in data:
        label = f"{row['model']}-m{row['m']}"
        assert label not in result and row["order"] == traces[label]
        check_count(row["order"], row["nodes"])
        result[label] = row
    assert len(result) == 70 and result.keys() == traces.keys()
    return result


def case(module, name, m, order):
    h, i, experts, slots = SHAPES[name]
    shape = m, h, experts, i, slots
    inputs = matched_inputs(name, m, mib=1)
    x, banks, weights, ids, activation, _, seed = inputs
    out = torch.empty_like(x)
    workspace = {
        key: torch.empty(sizes, device=x.device, dtype=dtype)
        for key, sizes, dtype in module._workspace_spec(shape)
    }

    def run():
        module.moe_nvfp4(
            x,
            *banks[0],
            weights,
            ids,
            activation=activation,
            out=out,
            workspace=workspace,
        )

    target = reference(inputs, module)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        run()
    graph.instantiate()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check = error(out, target)
    counts = node_counts(graph)
    check_count(order, counts)
    return {
        "model": name,
        "m": m,
        "seed": seed,
        "order": order,
        "nodes": counts,
        "check": check,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "graph_nodes.jsonl")
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--models", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << i for i in range(14)]
    )
    args = parser.parse_args()
    module = lesson(args.lessons, 8)
    traces = {}
    verify(module, traces)
    assert len(traces) == 70
    header = {
        "device": device(),
        "driver": digest(__file__),
        "selector": digest(module.__file__),
        "trace": digest(Path(__file__).with_name("launches.py")),
        "models": args.models,
        "ms": args.ms,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model, m in product(args.models, args.ms):
        if (model, m) in done:
            continue
        order = traces[f"{model}-m{m}"]
        result = case(module, model, m, order)
        append(args.out, result)
        print(model, m, result["nodes"], flush=True)


if __name__ == "__main__":
    main()
