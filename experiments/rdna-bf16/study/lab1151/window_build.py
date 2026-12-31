"""Link a private Octave sparse decode op to the installed WMMA kernel.

Use the vLLM Pixi environment. No in-place changes to vLLM or its libraries.
The installed op, a private control, and an experimental op can be compared
in one worker. gfx11 only.
"""

import argparse
import difflib
from pathlib import Path
import subprocess
import sysconfig

lab = Path(__file__).resolve().parent
build = lab / "runs/window"
tree = lab.parents[1] / "vllm-rdna3-nvfp4"
src = tree / "csrc/attention"
torch = Path(sysconfig.get_paths()["purelib"]) / "torch"


def part(s, before, after):
    start = s.index(before)
    return s[start : s.index(after, start)]


def once(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def rank(s):
    s = once(
        s,
        "  __shared__ int s_entry[kMaxWindowHits];",
        """  __shared__ int s_entry[kMaxWindowHits];
  __shared__ int s_original[kMaxWindowHits], s_column[kMaxWindowHits];""",
    )
    s = once(
        s,
        "      if (k < kMaxWindowHits) s_entry[k] = e;",
        """      if (k < kMaxWindowHits) {
        s_original[k] = e;
        s_column[k] = j;
      }""",
    )
    return once(
        s,
        "  const int n = min(s_count, kMaxWindowHits);",
        """  const int n = min(s_count, kMaxWindowHits);
  // Wave arrival order changes the FP32 reduction and can alter later tokens.
  // Restore the order of the input indices including repeated valid hits.
  if (tid < n) {
    const int col = s_column[tid];
    int rank = 0;
    for (int i = 0; i < n; ++i) rank += s_column[i] < col;
    s_entry[rank] = s_original[tid];
  }
  __syncthreads();""",
    )


def wave(s):
    """Use per-wave ordered compaction and a second level of eight offsets.

    Preserve positions with repeated indices. Cap the ordered result just
    as the original kernel caps its first 128 arrivals.
    """
    begin = s.index("  __shared__ int s_count;", s.index("window_attn_kernel("))
    end = s.index("  const float sl2 =", begin)
    return (
        s[:begin]
        + """  __shared__ int s_wave_hits[8][kMaxWindowHits];
  __shared__ int s_wave_size[8];
  const int qi = blockIdx.x, kvh = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int hpk = hq / hkv;
  const int req = q_to_req[qi];
  const int p = positions[qi];
  auto entry = [&](int j) {
    if (j >= topk || req < 0 || req >= num_reqs) return -1;
    const int t = indices[qi * sidx + j];
    const int d = p - t;
    if (t < 0 || d < 0 || (d >= kWindow && t >= kSinks)) return -1;
    const int lb = t / block_size;
    if (lb >= max_blocks) return -1;
    const int pb = block_table[req * max_blocks + lb];
    if (pb < 0 || pb >= num_phys_blocks) return -1;
    const int slot = pb * block_size + (t - lb * block_size);
    if (d < kWindow && wtags[slot & wmask] == slot) return slot & wmask;
    if (t < kSinks && stags[slot & smask] == slot)
      return (slot & smask) | (1 << 30);
    return -1;
  };
  // Keep one contiguous range per wave. Summing FP32 scores and values
  // in arrival order makes an otherwise identical graph non-repeatable.
  const int tiles = (topk + 255) / 256;
  int local = 0;
  for (int i = 0; i < tiles; ++i) {
    const int e = entry((w * tiles + i) * 32 + lane);
    const unsigned mask = static_cast<unsigned>(__ballot(e >= 0));
    const int k = local + __popc(mask & ((1u << lane) - 1));
    if (e >= 0 && k < kMaxWindowHits) s_wave_hits[w][k] = e;
    local += __popc(mask);
  }
  if (lane == 0) s_wave_size[w] = local;
  __syncthreads();
  int off = 0, total = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int cnt = s_wave_size[i];
    if (i < w) off += cnt;
    total += cnt;
  }
  const int n = min(total, kMaxWindowHits);
  for (int i = lane; i < local && off + i < n; i += 32)
    s_entry[off + i] = s_wave_hits[w][i];
  __syncthreads();
"""
        + s[end:]
    )


def compile_one(name, changes):
    namespace = f"lab_octave_{name}"
    original = (src / "octave_attn.cu").read_text()
    s = changes(original)
    path = "csrc/attention/octave_attn.cu"
    (build / f"{name}.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True), s.splitlines(True), "a/" + path, "b/" + path
            )
        )
    )
    # Keep only sparse decode. Reuse the loaded WMMA binary. gfx11 doesn't
    # run CDNA's optional reduction. hipify the stream helper alone.
    host = part(s, "int octave_decode_wmma(", "bool octave_reduce_mfma")
    reduce = part(s, "static void launch_reduce(", "void octave_decode(")
    reduce = (
        reduce[: reduce.index("  static const bool cdna3")]
        + reduce[reduce.index("  dim3 grid") :]
    )
    s = (
        s[: s.index("void octave_cache_store(")]
        + host
        + reduce
        + part(s, "void octave_decode_sparse(", "void octave_window_store(")
        + "\n#endif\n"
    )
    utils = (src.parent / "torch_utils.h").read_text()
    stream = part(
        utils,
        "inline cudaStream_t get_current_cuda_stream(",
        "// Utility to get the current cuBLAS",
    )
    s = once(
        s,
        '#include "../torch_utils.h"',
        """#include <hip/hip_runtime.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/headeronly/util/shim_utils.h>
#include <torch/csrc/stable/library.h>
"""
        + stream,
    )
    b = (src / "octave_torch_bindings.cpp").read_text()
    schema = part(b, '      "octave_decode_sparse(Tensor!', "  ops.def(")
    s += f"""
STABLE_TORCH_LIBRARY_FRAGMENT({namespace}, ops) {{
  ops.def(
{schema}
}}
STABLE_TORCH_LIBRARY_IMPL({namespace}, CUDA, ops) {{
  ops.impl("octave_decode_sparse", TORCH_BOX(&octave_decode_sparse));
}}
"""
    s = (
        s.replace("cudaStream_t", "hipStream_t")
        .replace("octave_decode_sparse(", f"{namespace}_decode_sparse(")
        .replace(
            "TORCH_BOX(&octave_decode_sparse)", f"TORCH_BOX(&{namespace}_decode_sparse)"
        )
        .replace(f'"{namespace}_decode_sparse(Tensor!', '"octave_decode_sparse(Tensor!')
    )
    s = (
        s.replace("namespace octave ", f"namespace {namespace}_impl ")
        .replace("using namespace octave;", f"using namespace {namespace}_impl;")
        .replace(
            f"namespace {namespace}_impl {{",
            f"namespace {namespace}_impl {{\nusing namespace octave;",
        )
    )
    s = s.replace("int octave_slot_bytes(", "static int octave_slot_bytes(")
    unit = build / (name + ".hip")
    unit.write_text(s)
    cmd = [
        "hipcc",
        "-std=c++20",
        "--offload-arch=gfx1151",
        "-DUSE_ROCM",
        "-fPIC",
        "-O3",
        "-fvisibility=hidden",
        "-shared",
        "-I" + str(src),
        "-I" + str(torch / "include"),
        str(unit),
        "-L" + str(torch / "lib"),
        "-L" + str(tree / "vllm"),
        "-l:_C_stable_libtorch.abi3.so",
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_hip",
        "-lc10",
        "-Wl,-z,defs",
        "-Wl,-rpath," + str(tree / "vllm"),
        "-o",
        str(build / (name + ".so")),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    variants = dict(control=lambda s: s, rank=rank, wave=wave)
    ap.add_argument("variants", nargs="+", choices=list(variants))
    build.mkdir(exist_ok=True, parents=True)
    for v in ap.parse_args().variants:
        compile_one(v, variants[v])
