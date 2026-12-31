"""Host checks for shared-expert experiments and processor replacement policy."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from fp32_head.pressure_review import decide
from shared_mlp import ordered, wide
from shared_mlp.wide_search import nominate, ranking


class MatrixTests(unittest.TestCase):
    def test_grid(self):
        for mid in (256, 512):
            for m in (16, 24, 32, 40, 48, 56, 64, 128, 512, 1856):
                c = wide.Matrix(bm=32, bn=16, waves_k=4, gate_rows=4)
                p, space, gates, rows, blocks, threads = wide.parameters(
                    m, True, c, mid, fused_activation=True
                )
                self.assertEqual(
                    (p[-1], space, gates, rows, blocks, threads),
                    (1, 4096, m // 4, 4, (m + 31) // 32 * (mid // 16) + m // 4, 128),
                )
                p, space, blocks, threads = wide.parameters(
                    m, False, replace(c, gate_rows=1), mid
                )
                self.assertEqual(
                    (p[-1], space, blocks, threads),
                    (0, 2048, (m + 31) // 32 * 128, 128),
                )
                for up in (True, False):
                    o = ordered.Ordered(rows=2, waves=2, columns=2)
                    cfg = ordered.parameters(4, up, o, mid)
                    self.assertEqual(cfg[-1], 2 * ((mid if up else 2048) // 4 + up))

    def test_qualified_wmma(self):
        from integration import shared
        from shared_mlp.wide_search import MS
        from shared_mlp.counters import geometry
        import preflight

        self.assertEqual(shared.WIDE_MS, frozenset(MS))
        table = {}
        for m in MS:
            for mid in (256, 512):
                row = {}
                for up in (True, False):
                    stage = "up" if up else "down"
                    c = wide.Matrix(bm=32, gate_rows=4 if up else 1)
                    params = wide.parameters(m, up, c, mid)
                    row[stage] = asdict(c)
                    self.assertEqual(
                        geometry(stage, m, mid * 2, row[stage]),
                        (params[-1], params[-1] * params[-2]),
                    )
                table[f"gfx1100/{m}/{mid * 2}/2048/2112"] = row
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "shared_wmma_routes.json"
            path.write_text(json.dumps(table))
            preflight.run([path])

    def test_ordered_grid(self):
        import preflight
        from shared_mlp.counters import geometry
        from shared_mlp.ordered_grid import schedules
        from lab1100.rdna_linear.row_dot import _row_parameters, RowDotConfig

        c = RowDotConfig(reduction=3)
        _row_parameters(1, 9216, 2048, c)
        for tweak in [dict(lanes=16), dict(waves=2), dict(chains=2), dict(rotate=1)]:
            with self.assertRaises(ValueError):
                _row_parameters(1, 9216, 2048, replace(c, **tweak))
        table = {}
        for m in range(1, 6):
            for mid in (256, 512):
                row = {}
                for up in (True, False):
                    stage = "up" if up else "down"
                    for o in schedules(m, up, mid, 8):
                        args = ordered.parameters(m, up, o, mid)
                        threads = 32 * args[1]
                        row[stage] = asdict(o)
                        self.assertEqual(
                            geometry(stage, m, mid * 2, row[stage]),
                            (threads, threads * args[-1]),
                        )
                table[f"gfx1151/{m}/{mid * 2}/2048/2112"] = row
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "shared_ordered_routes.json"
            path.write_text(json.dumps(table))
            preflight.run([path])

    def test_invalid(self):
        c = wide.Matrix()
        for cfg in (
            replace(c, bm=24),
            replace(c, cache=7),
            replace(c, bn=15),
            replace(c, gate_rows=3),
            replace(c, unroll=3),
            replace(c, waves_k=3),
            replace(c, bm=64, bn=32, waves_k=8),
        ):
            with self.assertRaises(ValueError):
                wide.parameters(16, True, cfg, 512)
        for cfg in (
            replace(c, order=1),
            replace(c, gate_rows=2),
            replace(c, waves_k=8, unroll=8),
        ):
            with self.assertRaises(ValueError):
                wide.parameters(16, False, cfg, 256)
        for cfg in (
            ordered.Ordered(rows=3),
            ordered.Ordered(columns=3),
            ordered.Ordered(preload=2),
        ):
            with self.assertRaises(ValueError):
                ordered.parameters(4, True, cfg, 256)

    def test_shared_study(self):
        controls = [[2.0] * 6, [2.0] * 6, [1.8] * 6]
        plan = {
            f"gfx1201/24/{k}": [asdict(wide.Matrix(unroll=t)) for t in (1, 2)]
            for k in ("up", "down")
        }
        data = [
            dict(
                key=k,
                mode="screen",
                tp=2,
                offset=0,
                errors=[0] * 5,
                rounds=6,
                orders=[
                    list(range(5)) if i % 2 else list(range(4, -1, -1))
                    for i in range(6)
                ],
                times={"rotate": controls + [[1.5] * 6, [1.2] * 6]},
                specs=v,
            )
            for k, v in plan.items()
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "measurements.jsonl"

            def write():
                p.write_text("".join(json.dumps(r) + "\n" for r in data))

            write()
            choices = nominate(plan, [p], 2, 1)["gfx1201/24/shared"]
            self.assertEqual(len(choices), 3)
            self.assertEqual([choices[-1][k]["unroll"] for k in ("up", "down")], [2, 2])
            data[0]["errors"][3] = 0.01
            write()
            with self.assertRaises(AssertionError):
                ranking(plan, [p], 2)
            data[0]["errors"][3] = 0
            data[0]["offset"] = 4
            write()
            with self.assertRaises(AssertionError):
                ranking(plan, [p], 2)


class CapPressureTests(unittest.TestCase):
    def test_require_unfused_rematch(self):
        def decision(*allowed):
            groups = {
                k: [{"key": {"approved": k in allowed}}, {"key": {"approved": True}}]
                for k in ("plain", "keep", "joint", "cap_only")
            }
            return decide(groups, "key")

        self.assertEqual(
            decision("plain", "keep", "joint", "cap_only"), ("plain", "joint")
        )
        self.assertEqual(decision("plain", "keep"), ("plain", "keep"))
        self.assertEqual(decision("plain"), (None, None))
        self.assertEqual(decision("joint"), (None, None))
        self.assertEqual(decision("joint", "cap_only"), (None, "cap_only"))
        self.assertEqual(decision("keep"), (None, None))


if __name__ == "__main__":
    unittest.main()
