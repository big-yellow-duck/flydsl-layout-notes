"""Repack checkpoint bytes once for the inference kernel."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RepackedWeights:
    words: torch.Tensor  # uint8 [K/8, N, 4]
    scales: torch.Tensor  # uint8 [K/32, N]


def repack_mxfp4_weights(packed, scales):
    """Prepare reusable contiguous copies on the checkpoint tensors' device."""
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("packed and scales must be tensors")
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("packed and scales must be uint8")
    if packed.device != scales.device or packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected two matrices on the same device")
    n, packed_k = packed.shape
    if min(n, packed_k) < 1 or packed_k % 16 or scales.shape != (n, packed_k // 16):
        raise ValueError(
            "expected checkpoint shapes [N,K/2] and [N,K/32] with complete scale groups"
        )
    channel_words = packed.reshape(n, packed_k // 4, 4)  # noqa: F841 (practice TODO)
    # TODO 1. Put the K-word axis first and keep the four bytes together.
    word_major = None
    if word_major is None:
        raise NotImplementedError("Fill in word_major.")
    # TODO 2. Place neighboring channels of one scale group together.
    scale_major = None
    if scale_major is None:
        raise NotImplementedError("Fill in scale_major.")
    return RepackedWeights(
        word_major.clone(memory_format=torch.contiguous_format),
        scale_major.clone(memory_format=torch.contiguous_format),
    )


def solve():
    n, k = 67, 96
    packed = torch.arange(n * k // 2).reshape(n, k // 2).byte()
    scales = (126 + torch.arange(n * k // 32).reshape(n, k // 32) % 3).byte()
    prepared = repack_mxfp4_weights(packed, scales)
    assert prepared.words.is_contiguous() and prepared.scales.is_contiguous()
    for channel in range(n):
        torch.testing.assert_close(
            prepared.words[:, channel].reshape(-1), packed[channel]
        )
        torch.testing.assert_close(prepared.scales[:, channel], scales[channel])
    assert prepared.words[4, 1].tolist() == [64, 65, 66, 67]
    assert prepared.scales[1, 1].item() == 127
    return "Channel 1, K=32–39 loads bytes [64,65,66,67] at offset 1076."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
