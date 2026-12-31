"""Make the matched diagnostic by only substituting attention-specific checks.

This writes a copy of our own diagnostic driver. It neither patches the vLLM
source nor loads any alternate Octave binary.
"""

import difflib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def source():
    original = (HERE / "check.py").read_text()
    s = once(original, "BF16-QSA FULL graphs", "stock Octave FULL graphs")
    s = once(s, "ten BF16 QSA layers", "ten stock Octave QSA layers")
    s = once(
        s,
        "HERE = Path(__file__).resolve().parent",
        "HERE = Path(__file__).resolve().parents[1]",
    )
    s = once(
        s,
        "from vllm.models.qwen4_exp.amd.ops import qsa",
        "qsa = torch.ops._C\n            self.sign_tensors = {}",
    )
    s = once(
        s,
        "qsa_call = qsa.qsa_sparse_paged_attention",
        "qsa_call = qsa.octave_decode_sparse",
    )
    s = once(
        s,
        """            def check_qsa(q, k_cache, v_cache, *a, **kw):
                assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
                if torch.cuda.is_current_stream_capturing():
                    attention[len(q)] += 1
                return qsa_call(q, k_cache, v_cache, *a, **kw)""",
        """            def check_qsa(*args, **kw):
                # Observe each recorded call without modifying its arguments.
                out, q, packed, _, _, _, tmp, keys, values, _, _, fmt, pos, wtab, wtags, stab, stags = args
                assert not kw and fmt == 19 and packed.dtype == torch.uint8
                assert tmp.dtype == torch.float32
                assert out.dtype == q.dtype == wtab.dtype == stab.dtype == torch.bfloat16
                assert pos is not None and wtags is not None and stags is not None
                assert keys.data_ptr() == values.data_ptr()
                if torch.cuda.is_current_stream_capturing():
                    attention[len(q)] += 1
                    self.sign_tensors[keys.data_ptr()] = keys
                return qsa_call(*args)""",
    )
    s = once(
        s,
        'patch.object(qsa, "qsa_sparse_paged_attention", check_qsa)',
        'patch.object(qsa, "octave_decode_sparse", check_qsa)',
    )
    s = once(
        s,
        'assert os.getenv("KV_DTYPE") == "bfloat16"',
        'assert os.getenv("KV_DTYPE") == "octave_k3v3_compact" and a.history',
    )
    s = once(
        s,
        """                qsa="qsa_sparse_paged_attention",
                qkv="torch.bfloat16",""",
        """                qsa="torch.ops._C.octave_decode_sparse",
                qkv="packed uint8 format=19 with BF16 window and sink tables",""",
    )
    s = once(
        s,
        """            cfg = s.llm.llm_engine.vllm_config""",
        """            from vllm.v1.attention.ops.rocm_octave import sign_bits
            def check_signs(location):
                expected = sign_bits(256)
                assert s.sign_tensors
                assert all(torch.equal(signs.cpu(), expected) for signs in s.sign_tensors.values())
                emit("signs", when=location, tables=len(s.sign_tensors), sha=sha256(expected.numpy().tobytes()).hexdigest())
            check_signs("before")
            cfg = s.llm.llm_engine.vllm_config""",
    )
    s = once(
        s,
        '        emit("complete", cases=len(written))',
        '            check_signs("after")\n        emit("complete", cases=len(written))',
    )
    return original, s


def generate():
    before, after = source()
    folder = HERE / "private"
    folder.mkdir(exist_ok=True)
    for name, payload in {
        "octave.py": after,
        "octave.diff": "".join(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                "check.py",
                "private/octave.py",
            )
        ),
    }.items():
        f = folder / name
        if f.exists():
            assert f.read_text() == payload
        else:
            f.write_text(payload)
    compile(after, "private/octave.py", "exec")


if __name__ == "__main__":
    generate()
