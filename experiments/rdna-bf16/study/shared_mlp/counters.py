"""Check the exact shared-expert dispatches in a registered vLLM worker."""

from pathlib import Path
from statistics import median
import argparse, csv, json, io

from lab1151.summarize_pmc import profile_samples

SYMBOLS = {"up": "_shared_swiglu", "down": "_shared_down"}


def decode(tag):
    method, m, n, k, pitch, step = tag.split("_")
    assert method in ("stock", "independent", "worker")
    return (int(m), int(n), int(k), int(pitch), method), int(step)


def geometry(stage, m, n, c):
    if "scalar_unroll" in c:
        assert stage == "up" and m in (6, 7, 8, 16)
        tiles = (n // 2) // (32 if c["pair"] else 64)
        return 128, 128 * (tiles + 1)
    if "sigmoid" in c:
        threads = 32 * c["waves"]
        cols = n // 2 if stage == "up" else 2048
        groups = cols // (c["columns"] * c["waves"]) + int(stage == "up")
        return threads, threads * (m // c["rows"]) * groups
    if "waves_k" in c:
        threads = 32 * c["waves_k"]
        rows = (m + c["bm"] - 1) // c["bm"]
        cols = (n // 2 if stage == "up" else 2048) // c["bn"]
        gates = m // c["gate_rows"] if stage == "up" else 0
        return threads, threads * (rows * cols + gates)
    if "lanes" in c:
        assert stage == "down"
        threads = 32 * c["waves"]
        return threads, 2048 * c["lanes"] // c["cols"]
    threads = 32 * c["waves"] * c["pack"]
    groups = (m // c["rows"]) * (n // 2 + 1 if stage == "up" else 2048 // c["pack"])
    return threads, threads * groups


def verify(folder, arch, table, prefix="gemm"):
    groups, invalid, per = profile_samples(
        folder.resolve(), decode, prefix=prefix, complete=True
    )
    assert groups and not invalid, (folder, len(invalid), list(invalid)[:2])
    expected = {}
    for key, plan in table.items():
        isa, *shape = key.split("/")
        assert isa == arch
        for method in ("stock", "independent", "worker"):
            expected[*map(int, shape), method] = (key, plan)
    assert set(expected) == set(per), (
        set(expected) - set(per),
        set(per) - set(expected),
    )
    for shape in sorted(expected):
        key, spec = expected[shape]
        m, n, _, _, method = shape
        samples = per[shape]
        assert set(samples) == set(range(5))
        traces = list(samples.values())
        signatures = {
            tuple(
                sorted(
                    (r["symbol"], r["Workgroup_Size"], r["Grid_Size"]) for r in trace
                )
            )
            for trace in traces
        }
        assert len(signatures) == 1, (key, signatures)
        for trace in traces:
            for stage, name in SYMBOLS.items():
                prefix_set = (name, "_shared_gate4") if stage == "up" else (name,)
                hits = [r for r in trace if r["symbol"].startswith(prefix_set)]
                if method == "worker" and spec[stage]:
                    assert len(hits) == 1, (key, hits)
                    r = hits[0]
                    assert r["symbol"].startswith("_shared_gate4") == (
                        "scalar_unroll" in spec[stage]
                    ), (key, r, spec)
                    assert r["symbol"].startswith("_shared_down_packed") == (
                        "lanes" in spec[stage]
                    ), (key, r, spec)
                    assert r["symbol"].startswith(name + "_wmma") == (
                        "waves_k" in spec[stage]
                    ), (key, r, spec)
                    assert r["symbol"].startswith(name + "_ordered") == (
                        "sigmoid" in spec[stage]
                    ), (key, r, spec)
                    assert r["Scratch_Size"] == 0, (key, r)
                    assert (r["Workgroup_Size"], r["Grid_Size"]) == geometry(
                        stage, m, n, spec[stage]
                    ), (key, r, spec)
                else:
                    assert not hits, (key, stage, trace)
            if method == "worker":
                lo = (1 if spec["up"] else 4) + (1 if spec["down"] else 2)
                assert len(trace) >= lo and (lo != 2 or len(trace) == lo), (key, trace)
            else:
                assert len(trace) >= 6, (key, trace)
        data = dict(
            key=key,
            method=method,
            up=bool(spec["up"]),
            down=bool(spec["down"]),
            replays=len(traces),
            dispatches=len(traces[0]),
            symbols=" / ".join(r["symbol"] for r in traces[0]),
        )
        for col in (
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Block_Size",
            "VGPR_Count",
            "Scratch_Size",
            "SQ_WAVES_sum",
            "SQ_INSTS_ALL_sum",
            "FETCH_SIZE",
        ):
            if not all(col in r for trace in traces for r in trace):
                assert col in ("SQ_INSTS_ALL_sum", "FETCH_SIZE"), col
                data[col] = None
                continue
            fn = (
                sum
                if col
                in ("Grid_Size", "SQ_WAVES_sum", "SQ_INSTS_ALL_sum", "FETCH_SIZE")
                else max
            )
            data[col] = median(fn(r[col] for r in trace) for trace in traces)
        yield data


def report(folder, arch, table, prefix="gemm", check=False):
    rows = list(verify(folder, arch, table, prefix))
    assert rows
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
    path = folder / "shared_by_shape.csv"
    if check:
        assert path.read_bytes() == out.getvalue().encode()
    else:
        path.write_bytes(out.getvalue().encode())
    print(
        arch,
        len(table),
        "routes",
        sum(r["dispatches"] * r["replays"] for r in rows),
        "dispatches",
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("arch")
    p.add_argument("--prefix", default="gemm")
    p.add_argument("--table", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    table = (
        a.table
        or Path(__file__).resolve().parents[1]
        / ("lab" + a.arch[3:])
        / "rdna_linear"
        / "shared_routes.json"
    )
    report(a.folder, a.arch, json.loads(table.read_bytes()), a.prefix, a.verify)
