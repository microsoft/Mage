"""Inference-only BF16 pointwise fusion with explicit eager rounding boundaries."""
import torch
import triton
import triton.language as tl


@triton.jit
def _modulate(X, P, IDS, Y, N: tl.constexpr, D: tl.constexpr,
              STRIDE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * D
    row, col = i // D, i % D
    sample = tl.load(IDS + row, row < N, other=0)
    p = sample * STRIDE + col
    x = tl.load(X + i, valid, other=0).to(tl.float32)
    shift = tl.load(P + p, valid, other=0).to(tl.float32)
    scale = tl.load(P + p + D, valid, other=0).to(tl.float32)
    # Eager produces BF16 intermediates for (1 + scale), then multiply, then add.
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    product = (x * factor).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, (product + shift).to(tl.bfloat16), valid)


@triton.jit
def _residual(X, U, P, IDS, Y, N: tl.constexpr, D: tl.constexpr,
              STRIDE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * D
    row, col = i // D, i % D
    sample = tl.load(IDS + row, row < N, other=0)
    gate = tl.load(P + sample * STRIDE + 2 * D + col, valid, other=0).to(tl.float32)
    x = tl.load(X + i, valid, other=0).to(tl.float32)
    u = tl.load(U + i, valid, other=0).to(tl.float32)
    product = (gate * u).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, (x + product).to(tl.bfloat16), valid)


def _check(x, params, sample_ids):
    d = x.shape[-1]
    n = x.numel() // d
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert params.dtype == x.dtype and params.device == x.device
    assert params.ndim == 2 and params.shape[1] == 3 * d and params.stride(1) == 1
    assert sample_ids.device == x.device and sample_ids.is_contiguous() and sample_ids.numel() == n
    return n, d


def modulate(x, params, sample_ids):
    n, d = _check(x, params, sample_ids)
    y = torch.empty_like(x)
    if n:
        _modulate[(triton.cdiv(n * d, 1024),)](
            x, params, sample_ids, y, n, d, params.stride(0), 1024,
            num_warps=4, enable_fp_fusion=False)
    return y


def residual(x, update, params, sample_ids):
    n, d = _check(x, params, sample_ids)
    assert update.dtype == x.dtype and update.device == x.device
    assert update.is_contiguous() and update.numel() == x.numel()
    y = torch.empty_like(x)
    if n:
        _residual[(triton.cdiv(n * d, 1024),)](
            x, update, params, sample_ids, y, n, d, params.stride(0), 1024,
            num_warps=4, enable_fp_fusion=False)
    return y
