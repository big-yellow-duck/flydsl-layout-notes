"""Separate vLLM initialization and allocator measurements from token latency."""

import argparse
import json
import re

from model_report import dump, runs

GIB = 1 << 30


def timing(log):
    def one(pattern):
        values = re.findall(pattern, log)
        assert len(values) == 1, (pattern, values)
        return tuple(map(float, values[0]))

    model_gib, load_s = one(
        r"Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds"
    )
    init_s, graphs_s = one(
        r"Worker startup took ([0-9.]+)s[^\n]+?CUDA graphs ([0-9.]+)s"
    )
    return dict(
        weights_GiB=model_gib,
        model_load_s=load_s,
        worker_startup_s=init_s,
        cuda_graphs_s=graphs_s,
        other_startup_s=round(init_s - load_s - graphs_s, 4),
    )


def serving(tags):
    for tag in tags:
        d = runs / tag
        log = (d / "server.log").read_text()
        assert "FULL_AND_PIECEWISE" in log
        yield dict(run=tag, mode=(d / "mode").read_text().strip(), **timing(log))


def offline(tags):
    key = None
    for tag in tags:
        d = json.loads((runs / tag / "allocator.json").read_bytes())
        memory = d["memory"]
        signature = (
            d["max_num_seqs"],
            d["cudagraph_mode"],
            d["sizes"],
            [r["stage"] for r in memory],
        )
        if key is None:
            key = signature
        assert key == signature and "FULL_AND_PIECEWISE" in key[1]
        assert memory[0]["stage"] == "loaded" and len(memory) > 1

        def size(i, kind, status):
            return round(memory[i][kind + "_bytes.all." + status] / GIB, 5)

        assert all(r["num_ooms"] == 0 for r in memory)
        for metric in ("allocated_bytes.all.peak", "reserved_bytes.all.peak"):
            assert max(r[metric] for r in memory) == memory[-1][metric]
        yield dict(
            run=tag,
            mode="selector" if d["selector"] else "stock",
            max_seqs=key[0],
            graph_sizes=" ".join(map(str, key[2])),
            captured_cases=len(memory) - 1,
            llm_startup_s=round(d["startup_s"], 4),
            loaded_allocated_GiB=size(0, "allocated", "current"),
            loaded_reserved_GiB=size(0, "reserved", "current"),
            peak_allocated_GiB=size(-1, "allocated", "peak"),
            peak_reserved_GiB=size(-1, "reserved", "peak"),
            alloc_retries=memory[-1]["num_alloc_retries"],
            **timing((runs / (tag + ".log")).read_text()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("server", "offline"))
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    records = list((serving if a.mode == "server" else offline)(a.tags))
    dest = runs / ("startup_" + a.mode + ".csv")
    dump(dest, records)
    print(dest, len(records))
