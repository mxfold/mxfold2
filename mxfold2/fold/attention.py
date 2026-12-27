"""Local self-attention using the original MultiheadAttention parameters."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def local_self_attention(attention: nn.MultiheadAttention, x: torch.Tensor,
                         distance: int) -> torch.Tensor:
    """Attend to exactly |i-j| <= distance without an L x L score/mask.

    Query blocks contain at most min(D+1, 128) positions. A single unfold
    creates their overlapping key/value neighborhoods, including the halo.
    Batched attention handles all blocks together: slicing the full sequence
    separately for each block would create quadratic slice-backward work.
    Attention work and saved activations are O(L(D+1)), including backward.
    """
    if distance < 0:
        raise ValueError('Attention distance must be non-negative')
    if (attention.in_proj_weight is None or attention.bias_k is not None
            or attention.bias_v is not None or attention.add_zero_attn):
        raise ValueError('Local attention requires standard shared-projection self-attention')

    if not attention.batch_first:
        x = x.transpose(0, 1)
    batch, length, channels = x.shape
    heads = attention.num_heads
    head_dim = channels // heads
    q, k, v = F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (t.reshape(batch, length, heads, head_dim).transpose(1, 2)
               for t in (q, k, v))
    dropout = attention.dropout if attention.training else 0.
    block_size = min(distance + 1, 128)
    blocks = (length + block_size - 1) // block_size
    padding = blocks * block_size - length
    window = block_size + 2 * distance
    q = F.pad(q, (0, 0, 0, padding)).reshape(batch * heads, blocks, block_size, head_dim)

    def neighborhoods(values):
        values = F.pad(values, (0, 0, distance, distance + padding))
        return values.unfold(2, window, block_size).transpose(-1, -2).flatten(0, 1)

    k, v = neighborhoods(k), neighborhoods(v)
    query_offsets = torch.arange(block_size, device=x.device)[:, None]
    key_offsets = torch.arange(-distance, block_size + distance, device=x.device)[None, :]
    local = (query_offsets - key_offsets).abs() <= distance
    key_positions = torch.arange(blocks, device=x.device)[:, None] * block_size + key_offsets
    valid_keys = (key_positions >= 0) & (key_positions < length)
    allowed = local[None, :, :] & valid_keys[:, None, :]
    # Original heads are folded into batch; blocks form the SDPA head axis.
    # This keeps 4D inputs for fused kernels without copying overlapping K/V.
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[None, :, :, :],
                                            dropout_p=dropout)
    output = output.reshape(batch, heads, blocks * block_size, head_dim)[:, :, :length, :]
    output = output.transpose(1, 2).reshape(batch, length, channels)
    output = attention.out_proj(output)
    return output if attention.batch_first else output.transpose(0, 1)


def local_transformer_layer(layer: nn.TransformerEncoderLayer,
                            x: torch.Tensor, distance: int) -> torch.Tensor:
    """Original encoder-layer order with local attention and unchanged weights.

    Call the layer's submodules explicitly: the fused Transformer fast path
    bypasses _sa_block overrides and would otherwise run global attention.
    """
    def attend(values):
        return layer.dropout1(local_self_attention(layer.self_attn, values, distance))

    def feed_forward(values):
        return layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(values)))))

    if layer.norm_first:
        x = x + attend(layer.norm1(x))
        return x + feed_forward(layer.norm2(x))
    x = layer.norm1(x + attend(x))
    return layer.norm2(x + feed_forward(x))
