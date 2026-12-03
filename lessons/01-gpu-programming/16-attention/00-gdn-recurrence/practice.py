"""Update one token of Gated DeltaNet state with one thread per value row."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 32


@flyc.kernel
def _gdn_recurrence(
    q: fx.Tensor,
    k: fx.Tensor,
    v: fx.Tensor,
    decay: fx.Tensor,
    beta: fx.Tensor,
    state: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    HV: fx.Constexpr,
    K: fx.Constexpr,
    V: fx.Constexpr,
    HEAD_RATIO: fx.Constexpr,
):
    # Keep the original ranks and strides while exposing sizes to the compiler.
    H = HV // HEAD_RATIO
    qk_layout = fx.make_layout((B, H, K), (H * K, K, 1))
    q_global_view = fx.make_view(fx.get_iter(q), qk_layout)
    k_global_view = fx.make_view(fx.get_iter(k), qk_layout)
    state_global_view = fx.make_view(
        fx.get_iter(state), fx.make_layout((B, HV, V, K), (HV * V * K, V * K, K, 1))
    )
    batch = fx.block_idx.z
    value_head = fx.block_idx.y
    # TODO 1. Select the Q/K head shared by this value head.
    query_head = None
    if query_head is None:
        raise NotImplementedError("Fill in query_head.")
    value_channel = fx.block_idx.x * THREADS + fx.thread_idx.x
    q_row = fx.slice(q_global_view, (batch, query_head, None))
    k_row = fx.slice(k_global_view, (batch, query_head, None))
    if value_channel < V:
        state_row = fx.slice(
            state_global_view, (batch, value_head, value_channel, None)
        )
        scalar_copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        q_fragment = fx.make_fragment_like(q_row)
        k_fragment = fx.make_fragment_like(k_row)
        state_fragment = fx.make_fragment_like(state_row)
        fx.copy(scalar_copy, q_row, q_fragment)
        fx.copy(scalar_copy, k_row, k_fragment)
        fx.copy(scalar_copy, state_row, state_fragment)

        # One lane owns the whole key axis of this value row.
        retention = decay[batch, value_head]
        prediction = fx.Float32(0)
        for key_channel in fx.range_constexpr(K):
            decayed = state_fragment[key_channel] * retention
            state_fragment[key_channel] = decayed
            prediction = prediction + decayed * k_fragment[key_channel]
        # TODO 2. Apply beta to the difference between the value and prediction.
        residual = None
        if residual is None:
            raise NotImplementedError("Fill in residual.")

        output_value = fx.Float32(0)
        for key_channel in fx.range_constexpr(K):
            next_state = (
                state_fragment[key_channel] + residual * k_fragment[key_channel]
            )
            state_fragment[key_channel] = next_state
            output_value = output_value + next_state * q_fragment[key_channel]
        fx.copy(scalar_copy, state_fragment, state_row)
        out[batch, value_head, value_channel] = output_value


@flyc.jit
def _launch_gdn_recurrence(
    q: fx.Tensor,
    k: fx.Tensor,
    v: fx.Tensor,
    decay: fx.Tensor,
    beta: fx.Tensor,
    state: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    HV: fx.Constexpr,
    K: fx.Constexpr,
    V: fx.Constexpr,
    HEAD_RATIO: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_recurrence(q, k, v, decay, beta, state, out, B, HV, K, V, HEAD_RATIO).launch(
        grid=(fx.ceildiv(V, THREADS), HV, B), block=(THREADS, 1, 1), stream=stream
    )


def gdn_recurrence(q, k, v, decay, beta, state, *, out=None):
    """Return the recurrent output and update the supplied FP32 state in place."""
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("q and k must share shape (B, H, K), with v shaped (B, HV, V)")
    batch, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[1:]
    if not 0 < key_dim <= 128 or min(batch, heads, value_heads, value_dim) <= 0:
        raise ValueError("use positive dimensions with at most 128 key channels")
    if v.shape[0] != batch or value_heads % heads:
        raise ValueError("batch dimensions must match and HV must be a multiple of H")
    if state.shape != (batch, value_heads, value_dim, key_dim):
        raise ValueError("state must be shaped (B, HV, V, K)")
    if decay.shape != (batch, value_heads) or beta.shape != decay.shape:
        raise ValueError("decay and beta must be shaped (B, HV)")
    if out is None:
        out = torch.empty_like(v)
    if out.shape != v.shape:
        raise ValueError("out must have the same shape as v")
    for tensor in (q, k, v, decay, beta, state, out):
        if (
            not tensor.is_cuda
            or tensor.device != q.device
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
        ):
            raise ValueError("use contiguous FP32 tensors on the same ROCm device")
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    _launch_gdn_recurrence(
        q,
        k,
        v,
        decay,
        beta,
        state,
        out,
        batch,
        value_heads,
        key_dim,
        value_dim,
        value_heads // heads,
        stream,
    )
    return out


def _reference(q, k, v, decay, beta, state):
    ratio = v.shape[1] // q.shape[1]
    q = q.repeat_interleave(ratio, dim=1)
    k = k.repeat_interleave(ratio, dim=1)
    previous = state * decay[..., None, None]
    prediction = torch.einsum("bhvk,bhk->bhv", previous, k)
    update = (v - prediction) * beta[..., None]
    next_state = previous + update[..., None] * k.unsqueeze(-2)
    return torch.einsum("bhvk,bhk->bhv", next_state, q), next_state


def solve():
    device = "cuda"
    q = torch.tensor([[[1.0, 1.0, 0.0, 0.0]]], device=device)
    k = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], device=device)
    v = torch.tensor([[[3.0, 1.0, -1.0, 2.0], [2.0, 0.0, 1.0, -1.0]]], device=device)
    decay = torch.tensor([[0.5, 0.25]], device=device)
    beta = torch.tensor([[0.5, 0.75]], device=device)
    state = torch.tensor(
        [
            [
                [
                    [2.0, 4.0, 0.0, 0.0],
                    [0.0, 6.0, 0.0, 0.0],
                    [4.0, 2.0, 0.0, 0.0],
                    [0.0, 0.0, 4.0, 0.0],
                ],
                [
                    [0.0, 4.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 4.0, 0.0],
                    [0.0, 0.0, 0.0, 4.0],
                ],
            ]
        ],
        device=device,
    )
    initial = state.clone()
    expected, expected_state = _reference(q, k, v, decay, beta, initial)
    out = gdn_recurrence(q, k, v, decay, beta, state)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(state, expected_state)
    assert out[0, 0, 0].item() == 4.0
    checkpoint = state[0, 0, 0].tolist()

    expected, expected_state = _reference(k, q, -v, decay, beta, expected_state)
    gdn_recurrence(k, q, -v, decay, beta, state, out=out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(state, expected_state)
    return f"head 0, value row 0: first state row {checkpoint}, first output 4.0"


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
