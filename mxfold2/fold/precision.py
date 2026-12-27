"""Storage precision for large neural pair matrices, independent of weights."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


_CPU_TILE_ELEMENTS = 1 << 22  # Approximately 16 MiB per FP32 tile, plus halos.


PAIR_SCORES = frozenset('score_' + name for name in (
    'basepair', 'helix_stacking', 'mismatch_external', 'mismatch_hairpin',
    'mismatch_internal', 'mismatch_multi', 'base_hairpin', 'base_internal',
    'base_multi', 'base_external',
))
PAIR_MATRICES = PAIR_SCORES | frozenset('count_' + name[6:] for name in PAIR_SCORES)


def cpu_matrix_dtype_name(value):
    aliases = {'float16': 'float16', 'fp16': 'float16', torch.float16: 'float16',
               'float32': 'float32', 'fp32': 'float32', torch.float32: 'float32'}
    if value not in aliases:
        raise ValueError('cpu-matrix-dtype must be float16 or float32')
    return aliases[value]


def cpu_matrix_dtype(value):
    return getattr(torch, cpu_matrix_dtype_name(value))


def _row_tile(x, start, end, padding):
    height = x.shape[2]
    tile = x[:, :, max(0, start - padding):min(height, end + padding), :].float()
    return F.pad(tile, (0, 0, max(0, padding - start), max(0, end + padding - height)))


class _HalfStorageConv2d(torch.autograd.Function):
    """Half maps with bounded FP32 convolution work, including backward.

    Some CPU half kernels allocate a full im2col workspace and are much slower
    than FP32. Tile the row axis and use optimized FP32 kernels on each tile.
    Save only the half input and the original small FP32 weights.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, padding):
        batch, channels, height, width = x.shape
        step = max(1, _CPU_TILE_ELEMENTS // (batch * max(channels, weight.shape[0]) * width))
        output = x.new_empty((batch, weight.shape[0], height, width))
        with torch.autocast('cpu', enabled=False):
            for start in range(0, height, step):
                end = min(start + step, height)
                tile = _row_tile(x, start, end, padding[0])
                values = F.conv2d(tile, weight, bias, padding=(0, padding[1]))
                output[:, :, start:end, :].copy_(values)
        ctx.save_for_backward(x, weight)
        ctx.padding, ctx.step, ctx.has_bias = padding, step, bias is not None
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        padding, step = ctx.padding, ctx.step
        height = x.shape[2]
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        db = weight.new_zeros(weight.shape[0]) if ctx.has_bias and ctx.needs_input_grad[2] else None
        with torch.autocast('cpu', enabled=False):
            if dx is not None:
                # For stride-one, same-padded convolution, the input gradient
                # is another convolution with rotated, transposed weights.
                # Read dy halos so no whole-map FP32 gradient buffer or
                # repeated slice-backward allocation is needed.
                reverse = weight.flip((2, 3)).transpose(0, 1).contiguous()
                for start in range(0, height, step):
                    end = min(start + step, height)
                    dy = _row_tile(grad_output, start, end, padding[0])
                    values = F.conv2d(dy, reverse, padding=(0, padding[1]))
                    dx[:, :, start:end, :].copy_(values)
            if dw is not None or db is not None:
                for start in range(0, height, step):
                    end = min(start + step, height)
                    dy = grad_output[:, :, start:end, :].float()
                    if dw is not None:
                        tile = _row_tile(x, start, end, padding[0])
                        dw.add_(torch.nn.grad.conv2d_weight(tile, weight.shape, dy,
                                                           padding=(0, padding[1])))
                    if db is not None:
                        db.add_(dy.sum((0, 2, 3)))
        return dx, dw, db, None


def cpu_half_conv2d(x, weight, bias, padding):
    if isinstance(padding, int):
        padding = (padding, padding)
    return _HalfStorageConv2d.apply(x, weight, bias, padding)


def cpu_half_linear(x, layer):
    # A linear map is a 1x1 convolution; use the same bounded implementation.
    shape = x.shape
    values = x.reshape(-1, shape[-1]).transpose(0, 1)[None, :, :, None]
    weight = layer.weight[:, :, None, None]
    output = cpu_half_conv2d(values, weight, layer.bias, (0, 0))
    return output[0, :, :, 0].transpose(0, 1).reshape(*shape[:-1], layer.out_features)
