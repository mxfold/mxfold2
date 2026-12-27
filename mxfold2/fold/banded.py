"""Pair features stored as (row i, offset j-i), without an N x N tensor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from .precision import cpu_half_conv2d


class _HalfBandedGroupNorm(torch.autograd.Function):
    """FP32 statistics and first-order gradients with bounded FP32 scratch.

    Keep the full feature map and saved activations in FP16. In particular,
    converting the whole map to float before normalization would defeat CPU
    matrix memory savings. Recompute normalized chunks during backward.
    """

    @staticmethod
    def forward(ctx, x, valid, weight, bias, eps):
        batch, channels = x.shape[:2]
        flat = x.reshape(batch, channels, -1)
        mask = valid.reshape(-1)
        step = max(1, (1 << 20) // (batch * channels))
        count = int(mask.sum()) * channels
        mean = torch.zeros((batch, 1, 1), dtype=torch.float32, device=x.device)
        for start in range(0, flat.shape[-1], step):
            part = flat[:, :, start:start + step].float()
            mean.add_(part.masked_fill(~mask[start:start + step], 0).sum((1, 2), keepdim=True))
        mean.div_(count)
        variance = torch.zeros_like(mean)
        for start in range(0, flat.shape[-1], step):
            part = flat[:, :, start:start + step].float() - mean
            variance.add_(part.square().masked_fill(~mask[start:start + step], 0).sum((1, 2), keepdim=True))
        rstd = torch.rsqrt(variance / count + eps)
        output = torch.empty_like(flat)
        for start in range(0, flat.shape[-1], step):
            part = (flat[:, :, start:start + step].float() - mean) * rstd
            if weight is not None:
                part = part * weight[None, :, None] + bias[None, :, None]
            output[:, :, start:start + step].copy_(part.masked_fill(~mask[start:start + step], 0))
        ctx.save_for_backward(x, valid, weight if weight is not None else x.new_empty(0), mean, rstd)
        ctx.affine, ctx.step, ctx.count = weight is not None, step, count
        return output.reshape_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, valid, weight, mean, rstd = ctx.saved_tensors
        batch, channels = x.shape[:2]
        flat, grad = x.reshape(batch, channels, -1), grad_output.reshape(batch, channels, -1)
        mask, step = valid.reshape(-1), ctx.step
        sum_grad, sum_grad_normalized = torch.zeros_like(mean), torch.zeros_like(mean)
        grad_weight = torch.zeros_like(weight) if ctx.affine else None
        grad_bias = torch.zeros_like(weight) if ctx.affine else None
        for start in range(0, flat.shape[-1], step):
            normalized = (flat[:, :, start:start + step].float() - mean) * rstd
            dy = grad[:, :, start:start + step].float().masked_fill(~mask[start:start + step], 0)
            if ctx.affine:
                grad_weight.add_((dy * normalized).sum((0, 2)))
                grad_bias.add_(dy.sum((0, 2)))
                dy = dy * weight[None, :, None]
            sum_grad.add_(dy.sum((1, 2), keepdim=True))
            sum_grad_normalized.add_((dy * normalized).sum((1, 2), keepdim=True))
        grad_input = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.empty_like(flat)
            for start in range(0, flat.shape[-1], step):
                normalized = (flat[:, :, start:start + step].float() - mean) * rstd
                dy = grad[:, :, start:start + step].float()
                if ctx.affine:
                    dy = dy * weight[None, :, None]
                dx = (dy - (sum_grad + normalized * sum_grad_normalized) / ctx.count) * rstd
                grad_input[:, :, start:start + step].copy_(dx.masked_fill(~mask[start:start + step], 0))
            grad_input = grad_input.reshape_as(x)
        return grad_input, None, grad_weight, grad_bias, None


def band_indices(length: int, distance: int, device):
    rows = torch.arange(length, device=device)[:, None]
    offsets = torch.arange(-distance, distance + 1, device=device)[None, :]
    columns = rows + offsets
    valid = (columns >= 0) & (columns < length)
    return rows.expand_as(columns), columns, valid


def banded_pairs(left: torch.Tensor, right: torch.Tensor, distance: int):
    """Return left/right features and a mask, using O(N * distance) storage."""
    _, length, _ = left.shape
    _, columns, valid = band_indices(length, distance, left.device)
    left = left[:, :, None, :].expand(-1, -1, 2 * distance + 1, -1)
    right = right[:, columns.clamp(0, length - 1), :]
    return left, right, valid


def band_to_dense(scores: torch.Tensor, distance: int) -> torch.Tensor:
    """Dense reference for small tests; folding itself never expands a band."""
    scores = scores.to('cpu')
    batch, length, _, channels = scores.shape
    rows, columns, valid = band_indices(length, distance, scores.device)
    dense = scores.new_zeros((batch, length, length, channels))
    dense[:, rows[valid], columns[valid], :] = scores[:, valid, :]
    return dense


def mask_pair_padding(scores: torch.Tensor, distance: int) -> torch.Tensor:
    """Zero invalid j positions in a band, including perturbation noise."""
    _, _, valid = band_indices(scores.shape[1], distance, scores.device)
    return scores.masked_fill(~valid[None, :, :, None], 0)


def banded_interval_sum(scores: torch.Tensor, distance: int) -> torch.Tensor:
    """Inclusive unpaired interval sums, without a square prefix-sum matrix."""
    batch, length = scores.shape[:2]
    scores = scores.reshape(batch, length)
    prefix = F.pad(scores.cumsum(dim=1), (1, 0))
    rows, columns, valid = band_indices(length, distance, scores.device)
    sums = prefix[:, (columns + 1).clamp(0, length)] - prefix[:, rows]
    return sums.masked_fill(~(valid & (columns >= rows))[None, :, :], 0)


def transpose_band(x: torch.Tensor, distance: int) -> torch.Tensor:
    """Transpose matrix coordinates of a (B, C, N, 2D+1) band."""
    _, columns, valid = band_indices(x.shape[2], distance, x.device)
    offsets = torch.arange(2 * distance, -1, -1, device=x.device)
    return x[:, :, columns.clamp(0, x.shape[2] - 1), offsets].masked_fill(
        ~valid[None, None, :, :], 0
    )


def banded_conv2d(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
    """Apply a Cartesian convolution in (i, j-i) coordinates.

    A kernel offset (a, b) becomes (a, b-a), so a normal Conv2d on the
    compressed array would incorrectly mix different base pairs.
    """
    height, width = conv.kernel_size
    if height % 2 == 0 or width % 2 == 0:
        raise ValueError('Banded pair convolutions require odd kernel sizes')
    indices = (
        torch.arange(width, device=x.device)[None, :]
        + height - 1 - torch.arange(height, device=x.device)[:, None]
    )
    indices = indices.expand(*conv.weight.shape)
    weight = conv.weight.new_zeros(
        (*conv.weight.shape[:3], width + height - 1)
    ).scatter(3, indices, conv.weight)
    if x.device.type == 'cpu' and x.dtype == torch.float16:
        return cpu_half_conv2d(x, weight, conv.bias, (height // 2, width // 2 + height // 2))
    return F.conv2d(x, weight, conv.bias,
                    padding=(height // 2, width // 2 + height // 2))


def banded_group_norm(x: torch.Tensor, valid: torch.Tensor,
                      norm: nn.GroupNorm) -> torch.Tensor:
    """GroupNorm(1, C) over real band cells, excluding edge padding."""
    if x.device.type == 'cpu' and x.dtype == torch.float16:
        return _HalfBandedGroupNorm.apply(x, valid, norm.weight, norm.bias, norm.eps)
    mask = valid[None, None, :, :]
    # Match GroupNorm's accumulation precision under autocast.
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    count = valid.sum() * x.shape[1]
    mean = values.masked_fill(~mask, 0).sum((1, 2, 3), keepdim=True) / count
    variance = (values - mean).square().masked_fill(~mask, 0).sum(
        (1, 2, 3), keepdim=True
    ) / count
    values = (values - mean) * torch.rsqrt(variance + norm.eps)
    if norm.affine:
        values = (values * norm.weight[None, :, None, None]
                  + norm.bias[None, :, None, None])
    return values.to(x.dtype).masked_fill(~mask, 0)
