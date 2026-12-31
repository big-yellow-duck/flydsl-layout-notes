"""CPU-only packaging tests. Run from rdna-bf16-shapes with python -m unittest test_bundle."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import bundle


class BundleTests(unittest.TestCase):
    def test_runtime_dependency_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "__init__.py").touch()
            (root / "ops.py").write_text("from .linear import run")
            (root / "linear.py").write_text("from . import execute")
            (root / "execute.py").write_text("import torch")
            for name in (
                "experiment.py",
                "weights.safetensors",
                "timing.jsonl",
                "model.json",
            ):
                (root / name).write_text("do not include")
            self.assertEqual(
                set(bundle.modules(root)),
                {"__init__.py", "ops.py", "linear.py", "execute.py"},
            )
            (root / "ops.py").write_text("from ..other import stuff")
            with self.assertRaises(ValueError):
                bundle.modules(root)

    def test_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ops.py"
            target = Path(tmp) / "other.py"
            target.touch()
            path.symlink_to(target)
            with self.assertRaises(ValueError):
                bundle.read_file(path)

    def test_exact_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "routes.json"
            p.write_text('{"gfx1100/8/16/8/8":{"kernel":"dot"},"gfx1151/8/16/8/8":{}}')
            table = json.loads(bundle.active_table(p, "1100"))
            self.assertEqual(table, {"gfx1100/8/16/8/8": {"kernel": "dot"}})
            for bad in (
                '{"gfx1100/4/16/8/8":{"kernel":"a","kernel":"b"}}',
                '{"gfx1100/4/16/8/8":{},"gfx1100/4/16/8/8":{}}',
                '{"host":"private"}',
                '{"gfx1100/4/16/8/0":{}}',
            ):
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    bundle.active_table(p, "1100")

    def test_plain_and_capped_wmma_cache_isolation(self):
        import preflight
        from fp32_head.search import search

        key = "gfx1151/16/201024/2304/2304"
        plain = next(
            s for s in search("gfx1151", 16, 201024, 2304) if s["kernel"] == "head_wmma"
        )
        capped = dict(plain, kernel="capped_wmma")
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "logits_eager_routes.json"
            fused = Path(tmp) / "capped_eager_routes.json"
            raw.write_text(json.dumps({key: plain}))
            fused.write_text(json.dumps({key: capped}))
            alt = Path(tmp) / "fast" / fused.name
            alt.parent.mkdir()
            alt.write_text(json.dumps({key: dict(capped, fast_cap=True)}))
            with patch.dict(sys.modules, {"fp32_head.ops": None}):
                counts = preflight.run([raw, fused, alt, fused, raw])
                self.assertIsNone(sys.modules["fp32_head.ops"])
            self.assertEqual(counts["failed"], 0)
            self.assertEqual((counts["fp32"], counts["capped"]), (5, 3))
            graph = Path(tmp) / "capped_routes.json"
            fused.rename(graph)
            counts = preflight.run([raw, graph, raw])
            self.assertEqual(counts["failed"], 0)
            self.assertEqual((counts["fp32"], counts["capped"]), (3, 1))
            invalid = Path(tmp) / "capped_other_routes.json"
            graph.rename(invalid)
            with self.assertRaises(ValueError):
                preflight.run([invalid])

    def test_split_k_workspace_and_reduction(self):
        import preflight

        split = {"kernel": "split_k", "stage_k": 64, "parts": 4}
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for arch in ("1100", "1151"):
                p = Path(tmp) / f"lab{arch}/rdna_linear/routes.json"
                p.parent.mkdir(parents=True)
                # Reuse a reduction with different vector counts, then
                # change vector width on a partially filled N tile.
                table = {
                    f"gfx{arch}/6/64/2048/2112": split,
                    f"gfx{arch}/64/272/8192/8256": split,
                    f"gfx{arch}/8/8600/2304/2304": dict(
                        split, reduction_width=2, reduction_threads=64
                    ),
                }
                p.write_text(json.dumps(table))
                paths.append(p)
            counts = preflight.run(paths)
            self.assertEqual(counts["failed"], 0)
            self.assertEqual((counts["split_k"], counts["multi-slab"]), (6, 0))

    def test_reproducible_zip_and_manifest(self):
        files = bundle.collect()
        self.assertIn("integration/backend.py", files)
        self.assertIn("integration/test_backend.py", files)
        self.assertIn(b"integration.test_backend", files["verify_routes.py"])
        self.assertNotIn(b"../../vllm-rdna3-nvfp4", files["integration/README.md"])
        self.assertIn("hc_gated/validated.py", files)
        self.assertIn("fp32_head/softcap.py", files)
        self.assertIn("lab1100/rdna_linear/workspace.py", files)
        self.assertIn("preflight.py", files)
        self.assertIn("capped_eager_routes.json", bundle.TABLES)
        self.assertIn("capped_routes.json", bundle.TABLES)
        for name in files:
            self.assertNotIn("..", Path(name).parts)
            self.assertFalse(Path(name).is_absolute())
            if name.startswith("lab"):
                lab, folder, leaf = name.split("/")
                self.assertIn(lab[3:], bundle.ARCHES)
                self.assertEqual(folder, "rdna_linear")
                if leaf in bundle.TABLES:
                    for key in json.loads(files[name]):
                        self.assertTrue(key.startswith("gfx" + lab[3:] + "/"))
                else:
                    self.assertTrue(leaf.endswith(".py"))
            elif name.startswith("integration/"):
                self.assertIn(name.split("/")[1], bundle.INTEGRATION)
            elif name.startswith("shared_mlp/"):
                self.assertIn(name.split("/")[1], bundle.SHARED)
            elif name.startswith("hc_gated/"):
                self.assertIn(name.split("/")[1], bundle.HC)
            elif name.startswith("fp32_head/"):
                self.assertIn(
                    name.split("/")[1], {"__init__.py", "ops.py", "softcap.py"}
                )
            else:
                self.assertIn(
                    name,
                    {
                        "README.md",
                        "NOTICE.md",
                        "LICENSE-vllm",
                        "SHA256SUMS",
                        "verify_routes.py",
                        "preflight.py",
                        "sweep_shapes.csv",
                    },
                )
            if name.endswith(".py"):
                compile(files[name], name, "exec")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
            bundle.pack(a, files)
            bundle.pack(b, dict(reversed(files.items())))
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with ZipFile(a) as z:
                self.assertIsNone(z.testzip())
                lines = z.read("rdna-bf16/SHA256SUMS").decode().splitlines()
                self.assertEqual(len(lines), len(z.namelist()) - 1)
                for line in lines:
                    digest, member = line.split("  ")
                    payload = z.read("rdna-bf16/" + member)
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
