"""Check the freshly built gfx1151 modules in the target vLLM environment."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import vllm

parser = argparse.ArgumentParser()
parser.add_argument("--stage", action="store_true")
args = parser.parse_args()
if args.stage:
    vllm.__path__.insert(0, str(Path("native-build").resolve()))
from vllm import _C_stable_libtorch as dense
from vllm import _custom_ops as ops
from vllm import _moe_C_stable_libtorch as moe
from vllm import envs
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.platforms import current_platform

assert current_platform.is_rocm() and envs.VLLM_ROCM_USE_SKINNY_GEMM
assert "vllm._rocm_C" not in sys.modules
device = torch.cuda.get_device_properties(0)
assert "gfx1151" in device.gcnArchName
cu = device.multi_processor_count
print(device.name, device.gcnArchName, cu, torch.__version__, torch.version.hip)
versions = {}
for module in (dense, moe):
    path = Path(module.__file__).resolve()
    assert path.parent == (
        Path("native-build").resolve()
        if args.stage
        else Path(vllm.__file__).resolve().parent
    )
    with path.open("rb") as f:
        versions[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    print(path, versions[path.name])
for op in (
    "_rocm_C::wvSplitK",
    "_rocm_C::LLMM1",
    "_rocm_C::wvSplitKrc",
    "_moe_C::topk_softmax",
    "_moe_C::moe_align_block_size",
):
    table = torch._C._dispatch_dump_table(op).splitlines()
    assert any(row.startswith("CUDA:") for row in table), (op, table[:2])
    print(op, next(row for row in table if row.startswith("CUDA:"))[:185])

torch.manual_seed(17)
errors = []
for n, k, m in [
    (1, 2048, 256),
    (2, 2048, 1024),
    (3, 2048, 2048),
    (4, 512, 2048),
    (5, 2048, 2048),
]:
    x = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((m, k), device="cuda") * k**-0.5).bfloat16()
    y = ops.wvSplitK(w, x, cu)
    ref = torch.nn.functional.linear(x.float(), w.float())
    rel = float(
        torch.linalg.vector_norm(y.float() - ref) / torch.linalg.vector_norm(ref)
    )
    z = rocm_unquantized_gemm_impl(x, w)
    dispatch_rel = float(
        torch.linalg.vector_norm(z.float() - ref) / torch.linalg.vector_norm(ref)
    )
    assert max(rel, dispatch_rel) < 0.01 and y.shape == ref.shape, (
        n,
        rel,
        dispatch_rel,
    )
    errors.append({"n": n, "k": k, "m": m, "wvSplitK": rel, "dispatch": dispatch_rel})
    print("BF16", n, k, m, "relative L2", rel, dispatch_rel)
if not args.stage:
    Path("results").mkdir(exist_ok=True)
    Path("results/native.json").write_text(
        json.dumps(
            {
                "arch": device.gcnArchName,
                "torch": torch.__version__,
                "hip": torch.version.hip,
                "extensions": versions,
                "relative_errors": errors,
            },
            indent=2,
        )
        + "\n"
    )
