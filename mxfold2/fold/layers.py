from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedding import OneHotEmbedding, SparseEmbedding
from .transformer import TransformerLayer
from .attention import local_self_attention
from .precision import cpu_matrix_dtype_name, cpu_half_conv2d, cpu_half_linear
from .banded import (band_indices, banded_pairs,
                     transpose_band, banded_conv2d, banded_group_norm)

# Bound copies needed to flatten non-contiguous pairs for the final layers.
_PAIR_TILE_CELLS = 65536
# Small single-sample CPU convolutions can switch kernels when splitting
# directions. Keep their original batch shape to avoid FP16 rounding drift.
_DENSE_CPU_MIN_CELLS = 4096


def drop_path(x: torch.Tensor, survival_prob: float, training: bool) -> torch.Tensor:
    """Apply stochastic depth (drop path) regularization.

    During training, randomly drops the entire residual path with probability (1 - survival_prob).
    During inference, returns x unchanged.

    Args:
        x: Input tensor (residual to potentially drop)
        survival_prob: Probability that the path survives (1.0 = always survives = disabled)
        training: Whether in training mode

    Returns:
        Scaled tensor or zeros
    """
    if not training or survival_prob >= 1.0:
        return x
    if survival_prob <= 0.0:
        return torch.zeros_like(x)

    batch_size = x.shape[0]
    random_tensor = torch.rand(batch_size, *([1] * (x.dim() - 1)), device=x.device, dtype=x.dtype)
    binary_mask = (random_tensor < survival_prob).to(x.dtype)
    return x * binary_mask / survival_prob  # Scale to maintain expected value


class CNNLayer(nn.Module):
    def __init__(self, n_in: int,
        num_filters: tuple[int, ...] = (128,),
        filter_size: tuple[int, ...] = (7,),
        pool_size: tuple[int, ...] = (1,),
        dilation: int = 1, dropout_rate: float = 0.0, resnet: bool = False,
        resnet_every_n: int = 1,
        stochastic_depth_probs: tuple[float, ...] | None = None) -> None:
        super(CNNLayer, self).__init__()
        self.resnet = resnet
        self.resnet_every_n = resnet_every_n
        self.stochastic_depth_probs = stochastic_depth_probs
        self.net = nn.ModuleList()
        for n_out, ksize, p in zip(num_filters, filter_size, pool_size):
            self.net.append( 
                nn.Sequential( 
                    nn.Conv1d(n_in, n_out, kernel_size=ksize, dilation=2**dilation, padding=2**dilation*(ksize//2)),
                    nn.MaxPool1d(p, stride=1, padding=p//2) if p > 1 else nn.Identity(),
                    nn.GroupNorm(1, n_out), # same as LayerNorm?
                    nn.CELU(), 
                    nn.Dropout(p=dropout_rate) ) )
            n_in = n_out


    def forward(self, x: torch.Tensor) -> torch.Tensor: # (B=1, 4, N)
        x_skip = None
        for i, net in enumerate(self.net):
            if i % self.resnet_every_n == 0:
                x_skip = x  # save the starting point for skip connection
            x_a = net(x)
            # apply skip connection at the last layer of each block
            if self.resnet and (i + 1) % self.resnet_every_n == 0 and x_skip.shape[1] == x_a.shape[1]:
                # Apply stochastic depth to residual
                if self.stochastic_depth_probs is not None and i < len(self.stochastic_depth_probs):
                    x_a = drop_path(x_a, self.stochastic_depth_probs[i], self.training)
                x = x_skip + x_a
            else:
                x = x_a
        return x


class CNNLSTMEncoder(nn.Module):
    def __init__(self, n_in: int,
            num_filters: tuple[int, ...] = (256,),
            filter_size: tuple[int, ...] = (7,),
            pool_size: tuple[int, ...] = (1,),
            dilation: int = 0,
            num_lstm_layers: int = 0, num_lstm_units: int = 0,
            num_att: int = 0, dropout_rate: float = 0.0,
            dropout_rate_1d_cnn: float | None = None,
            dropout_rate_lstm: float | None = None,
            resnet: bool = True,
            resnet_every_n: int = 1,
            stochastic_depth_probs: tuple[float, ...] | None = None) -> None:

        super(CNNLSTMEncoder, self).__init__()
        self.resnet = resnet
        self.resnet_every_n = resnet_every_n
        self.n_in = self.n_out = n_in
        while len(num_filters) > len(filter_size):
            filter_size = tuple(filter_size) + (filter_size[-1],)
        while len(num_filters) > len(pool_size):
            pool_size = tuple(pool_size) + (pool_size[-1],)
        if num_lstm_layers == 0 and num_lstm_units > 0:
            num_lstm_layers = 1

        # Resolve dropout rates with fallback
        effective_cnn_dropout = dropout_rate_1d_cnn if dropout_rate_1d_cnn is not None else dropout_rate
        effective_lstm_dropout = dropout_rate_lstm if dropout_rate_lstm is not None else dropout_rate

        self.dropout = nn.Dropout(p=effective_lstm_dropout)
        self.conv = self.lstm = self.att = None

        if len(num_filters) > 0 and num_filters[0] > 0:
            self.conv = CNNLayer(n_in, num_filters, filter_size, pool_size, dilation,
                                 dropout_rate=effective_cnn_dropout, resnet=self.resnet,
                                 resnet_every_n=self.resnet_every_n,
                                 stochastic_depth_probs=stochastic_depth_probs)
            self.n_out = n_in = num_filters[-1]

        if num_lstm_layers > 0:
            self.lstm = nn.LSTM(n_in, num_lstm_units, num_layers=num_lstm_layers, batch_first=True, bidirectional=True,
                            dropout=effective_lstm_dropout if num_lstm_layers>1 else 0)
            self.n_out = n_in = num_lstm_units*2
            self.lstm_ln = nn.LayerNorm(self.n_out)

        if num_att > 0:
            self.att = nn.MultiheadAttention(self.n_out, num_att, dropout=effective_lstm_dropout)


    def forward(self, x: torch.Tensor, max_pair_distance: int | None = None) -> torch.Tensor: # (B, n_in, N)
        if self.conv is not None:
            x = self.conv(x) # (B, C, N)
        x = torch.transpose(x, 1, 2) # (B, N, C)

        if self.lstm is not None:
            x_a, _ = self.lstm(x)
            x_a = self.lstm_ln(x_a)
            x_a = self.dropout(F.celu(x_a)) # (B, N, H*2)
            x = x + x_a if self.resnet and x.shape[2]==x_a.shape[2] else x_a

        if self.att is not None:
            x = torch.transpose(x, 0, 1)
            if max_pair_distance is not None and max_pair_distance < x.shape[0] - 1:
                x_a = local_self_attention(self.att, x, max_pair_distance)
            else:
                x_a, _ = self.att(x, x, x)
            x = x + x_a
            x = torch.transpose(x, 0, 1)

        return x


class Transform2D(nn.Module):
    def __init__(self, join: str = 'cat', context_length: int = 0):
        super(Transform2D, self).__init__()
        self.join = join

    def dense_triangle(self, left, right, lower, diag):
        """Build one writable CNN input without an intermediate NHWC map."""
        b, n, c = left.shape
        left = left.transpose(1, 2).unsqueeze(-1)
        right = right.transpose(1, 2).unsqueeze(-2)
        if self.join == 'cat':
            x = left.new_empty(b, 2*c, n, n)
            x[:, :c].copy_(left)
            x[:, c:].copy_(right)
        elif self.join == 'add':
            x = left + right
        elif self.join == 'mul':
            x = left * right
        else:
            raise ValueError(f'Unsupported pair join: {self.join}')
        return x.tril_(-1) if lower else x.triu_(diag)


    def forward(self, x_l: torch.Tensor, x_r: torch.Tensor,
                max_pair_distance: int | None = None) -> torch.Tensor:
        assert(x_l.shape == x_r.shape)
        B, N, C = x_l.shape
        if max_pair_distance is not None and max_pair_distance < N - 1:
            x_l, x_r, valid = banded_pairs(x_l, x_r, max_pair_distance)
            if self.join == 'cat':
                x = torch.cat((x_l, x_r), dim=3)
            elif self.join == 'add':
                x = x_l + x_r
            elif self.join == 'mul':
                x = x_l * x_r
            else:
                raise RuntimeError('not implemented')
            return x.masked_fill(~valid[None, :, :, None], 0)
        x_l = x_l.view(B, N, 1, C).expand(B, N, N, C)
        x_r = x_r.view(B, 1, N, C).expand(B, N, N, C)
        if self.join=='cat':
            x = torch.cat((x_l, x_r), dim=3) # (B, N, N, C*2)
        elif self.join=='add':
            x = x_l + x_r # (B, N, N, C)
        elif self.join=='mul':
            x = x_l * x_r # (B, N, N, C)
        else:
            raise(RuntimeError('not implemented'))

        return x


class PairedLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int = 1,
            filters: tuple[int, ...] = (),
            ksize: tuple[int, ...] = (),
            fc_layers: tuple[int, ...] = (),
            dropout_rate: float = 0.0,
            fc_dropout_rate: float = 0.0,
            exclude_diag: bool = True, resnet: bool = True,
            paired_opt: str = "0_1_1",
            resnet_every_n: int = 1,
            stochastic_depth_probs: tuple[float, ...] | None = None,
            checkpoint_pair_cnn: bool = False) -> None:
        super(PairedLayer, self).__init__()

        self.resnet = resnet
        self.resnet_every_n = resnet_every_n
        self.stochastic_depth_probs = stochastic_depth_probs
        self.exclude_diag = exclude_diag
        self.paired_opt = paired_opt
        self.checkpoint_pair_cnn = checkpoint_pair_cnn
        while len(filters) > len(ksize):
            ksize = tuple(ksize) + (ksize[-1],)

        self.conv = nn.ModuleList()
        for m, k in zip(filters, ksize):
            self.conv.append(
                nn.Sequential(
                    nn.Conv2d(n_in, m, k, padding=k//2),
                    nn.GroupNorm(1, m),
                    nn.CELU(),
                    nn.Dropout(p=dropout_rate) ) )
            n_in = m

        fc = []
        for m in fc_layers:
            fc += [
                nn.Linear(n_in, m),
                nn.LayerNorm(m),
                nn.CELU(),
                nn.Dropout(p=fc_dropout_rate) ]
            n_in = m
        fc += [ nn.Linear(n_in, n_out) ]
        self.fc = nn.Sequential(*fc)

        if paired_opt not in ('0_1_1', 'symmetric', 'fixed'):
            raise ValueError(f'Unknown paired_opt: {paired_opt}')

    def _conv_block(self, x, block, reuse=False):
        if x.device.type == 'cpu' and x.dtype == torch.float16:
            y = cpu_half_conv2d(x, block[0].weight, block[0].bias, block[0].padding)
        elif reuse:
            y = block[0](x)
        else:
            return block(x)
        y = block[1](y)
        if reuse:
            return F.celu_(y, alpha=block[2].alpha)
        return block[3](block[2](y))

    def _forward_fc(self, x):
        for layer in self.fc:
            if x.device.type == 'cpu' and x.dtype == torch.float16 and isinstance(layer, nn.Linear):
                x = cpu_half_linear(x, layer)
            else:
                x = layer(x)
        return x

    def forward_banded(self, x: torch.Tensor, distance: int) -> torch.Tensor:
        """Run the existing pair head without allocating square feature maps."""
        batch, length, width, _ = x.shape
        _, _, valid = band_indices(length, distance, x.device)
        offsets = torch.arange(-distance, distance + 1, device=x.device)
        diag = 1 if self.exclude_diag or self.paired_opt == 'symmetric' else 0
        upper = (offsets >= diag)[None, None, None, :]
        lower = (offsets < 0)[None, None, None, :]
        mask = valid[None, None, :, :]
        x = x.permute(0, 3, 1, 2)
        if self.paired_opt == 'symmetric':
            x = x.masked_fill(~upper, 0)
        else:
            x = torch.cat((x.masked_fill(~upper, 0),
                           x.masked_fill(~lower, 0)), dim=0)
        x_skip = None
        for i, conv in enumerate(self.conv):
            if i % self.resnet_every_n == 0:
                x_skip = x
            x_a = banded_conv2d(x, conv[0])
            x_a = banded_group_norm(x_a, valid, conv[1])
            x_a = conv[3](conv[2](x_a)).masked_fill(~mask, 0)
            if (self.resnet and (i + 1) % self.resnet_every_n == 0
                    and x_skip.shape[1] == x_a.shape[1]):
                if self.stochastic_depth_probs is not None and i < len(self.stochastic_depth_probs):
                    x_a = drop_path(x_a, self.stochastic_depth_probs[i], self.training)
                x = x_skip + x_a
            else:
                x = x_a
        if self.paired_opt == 'symmetric':
            x = x.masked_fill(~upper, 0)
            x = x + transpose_band(x, distance)
        else:
            x_u, x_l = x.split(batch, dim=0)
            x = x_u.masked_fill(~upper, 0)
            if self.paired_opt == 'fixed':
                x = x + x_l.masked_fill(~lower, 0)
            # Preserve the legacy 0_1_1 head, which discards its lower half.
        x = x.permute(0, 2, 3, 1).reshape(batch * length * width, -1)
        x = self._forward_fc(x).reshape(batch, length, width, -1)
        return x.masked_fill(~valid[None, :, :, None], 0)


    def _dense_cnn(self, x, reuse=False):
        # A direction is one GroupNorm sample. Keep all spatial coordinates
        # through the last residual, including the initially masked triangle.
        skip = None
        for i, block in enumerate(self.conv):
            if self.resnet and i % self.resnet_every_n == 0:
                skip = x
            if self.checkpoint_pair_cnn and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(self._conv_block, x, block, use_reentrant=False)
            else:
                x = self._conv_block(x, block, reuse)
            if skip is not None and (i + 1) % self.resnet_every_n == 0:
                if skip.shape[1] == x.shape[1]:
                    if self.stochastic_depth_probs is not None and i < len(self.stochastic_depth_probs):
                        x = drop_path(x, self.stochastic_depth_probs[i], self.training)
                    x = x.add_(skip) if reuse and x.dtype == skip.dtype else skip + x
                skip = None
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dense training and direct calls with preassembled pair features."""
        b, n = x.shape[:2]
        diag = int(self.exclude_diag or self.paired_opt == 'symmetric')
        x = x.permute(0, 3, 1, 2)
        if self.paired_opt == 'symmetric':
            x = x.triu(1)
        else:
            # Preserve both samples during training, including Dropout RNG.
            x = torch.cat((x.triu(diag), x.tril(-1)))
        x = self._dense_cnn(x)
        upper = x[:b].triu(diag)
        if self.paired_opt == 'fixed':
            upper = upper + x[b:].tril(-1)
        elif self.paired_opt == 'symmetric':
            upper = upper + upper.transpose(2, 3)
        # The legacy 0_1_1 head discards the entire lower branch.
        x = upper.permute(0, 2, 3, 1).reshape(b*n*n, -1)
        return self._forward_fc(x).view(b, n, n, -1)

    def infer_dense(self, transform, left, right):
        """Compute dense pair scores without overlapping two CNN directions."""
        b, n = left.shape[:2]
        diag = int(self.exclude_diag or self.paired_opt == 'symmetric')
        step = max(1, _PAIR_TILE_CELLS // (b*n))
        output = None
        for lower in ((False, True) if self.paired_opt == 'fixed' else (False,)):
            x = self._dense_cnn(transform.dense_triangle(left, right, lower, diag), reuse=True)
            if lower:
                x.tril_(-1)
            else:
                x.triu_(diag)
            for start in range(0, n, step):
                end = min(start + step, n)
                rows = slice(start, end)
                cols = slice(0, end) if lower else slice(start, n)
                tile = x[:, :, rows, cols].permute(0, 2, 3, 1)
                scores = self._forward_fc(tile.reshape(-1, x.shape[1]))
                scores = scores.view(*tile.shape[:3], -1)
                if output is None:
                    output = scores.new_empty(b, n, n, scores.shape[-1])
                    if self.paired_opt == '0_1_1' and step < n:
                        # The discarded triangle still receives FC(0), including biases.
                        output.copy_(self._forward_fc(x.new_zeros(1, x.shape[1])))
                if lower:
                    output[:, rows, :start].copy_(scores[:, :, :start])
                else:
                    output[:, rows, cols].copy_(scores)
                    if self.paired_opt == 'symmetric':
                        # Mirror after FC. Diagonal cells must retain FC(0).
                        output[:, end:, rows].copy_(scores[:, :, end-start:].transpose(1, 2))
                if lower or self.paired_opt == 'symmetric':
                    # Only the diagonal tile overlaps the two triangles.
                    square = output[:, rows, rows]
                    values = scores[:, :, start:] if lower else square.transpose(1, 2)
                    mask = torch.ones(end-start, end-start, device=x.device, dtype=torch.bool).tril_(-1)
                    square.copy_(torch.where(mask[..., None], values, square))
                del tile, scores
            del x
        return output


class UnpairedLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int = 1,
        filters: tuple[int, ...] = (),
        ksize: tuple[int, ...] = (),
        fc_layers: tuple[int, ...] = (),
        dropout_rate: float = 0.0,
        fc_dropout_rate: float = 0.0,
        resnet: bool = True,
        resnet_every_n: int = 1,
        stochastic_depth_probs: tuple[float, ...] | None = None) -> None:
        super(UnpairedLayer, self).__init__()

        self.resnet = resnet
        self.resnet_every_n = resnet_every_n
        self.stochastic_depth_probs = stochastic_depth_probs
        while len(filters) > len(ksize):
            ksize = tuple(ksize) + (ksize[-1],)

        self.conv = nn.ModuleList()
        for m, k in zip(filters, ksize):
            self.conv.append(
                nn.Sequential(
                    nn.Conv1d(n_in, m, k, padding=k//2),
                    nn.GroupNorm(1, m),
                    nn.CELU(),
                    nn.Dropout(p=dropout_rate) ) )
            n_in = m

        fc = []
        for m in fc_layers:
            fc += [
                nn.Linear(n_in, m),
                nn.LayerNorm(m),
                nn.CELU(),
                nn.Dropout(p=fc_dropout_rate)]
            n_in = m
        fc += [ nn.Linear(n_in, n_out) ] # , nn.LayerNorm(n_out) ]
        self.fc = nn.Sequential(*fc)


    def forward(self, x: torch.Tensor, x_base: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape
        x = x.transpose(1, 2) # (B, n_in, N)
        x_skip = None
        for i, conv in enumerate(self.conv):
            if i % self.resnet_every_n == 0:
                x_skip = x
            x_a = conv(x)
            if self.resnet and (i + 1) % self.resnet_every_n == 0 and x_skip.shape[1] == x_a.shape[1]:
                # Apply stochastic depth to residual
                if self.stochastic_depth_probs is not None and i < len(self.stochastic_depth_probs):
                    x_a = drop_path(x_a, self.stochastic_depth_probs[i], self.training)
                x = x_skip + x_a
            else:
                x = x_a
        x = x.transpose(1, 2).view(B*N, -1) # (B, N, n_out)
        x = self.fc(x)
        return x.view(B, N, -1)


class LengthLayer(nn.Module):
    def __init__(self, n_in: int | tuple[int, int], 
            layers: tuple[int, ...] = (), dropout_rate: float = 0.5) -> None:
        super(LengthLayer, self).__init__()
        self.n_in = n_in
        n = n_in if isinstance(n_in, int) else np.prod(n_in).astype(int)

        l = []
        for m in layers:
            l += [ nn.Linear(n, m), nn.CELU(), nn.Dropout(p=dropout_rate) ]
            n = m
        l += [ nn.Linear(n, 1) ]
        self.net = nn.Sequential(*l)

        if isinstance(self.n_in, int):
            self.x = torch.tril(torch.ones((self.n_in, self.n_in)))
        else:
            n = np.prod(self.n_in).astype(int)
            x = np.fromfunction(lambda i, j, k, l: np.logical_and(k<=i ,l<=j), (*self.n_in, *self.n_in))
            self.x = torch.from_numpy(x.astype(np.float32)).reshape(n, n)


    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return self.net(x)


    def make_param(self):
        device = next(self.net.parameters()).device
        x = self.forward(self.x.to(device))
        return x.reshape((self.n_in,) if isinstance(self.n_in, int) else self.n_in)


class NeuralNet(nn.Module):
    @staticmethod
    def _parse_stochastic_depth(value: str | None, num_layers: int) -> tuple[float, ...] | None:
        """Parse stochastic depth string to tuple of survival probabilities."""
        if value is None:
            return None
        values = [float(x.strip()) for x in value.split(',')]
        if len(values) == 1:
            # Single value: apply to all layers
            return tuple([values[0]] * num_layers)
        elif len(values) == num_layers:
            return tuple(values)
        else:
            raise ValueError(f"Stochastic depth: expected 1 or {num_layers} values, got {len(values)}")

    def __init__(self, embed_size: int = 0,
            num_filters: tuple[int, ...] = (96,),
            filter_size: tuple[int, ...] = (5,),
            dilation: int = 0,
            pool_size: tuple[int, ...] = (1,),
            num_lstm_layers: int = 0, num_lstm_units: int = 0, num_att: int = 0,
            num_transformer_layers: int = 0, num_transformer_hidden_units: int = 2048,
            num_transformer_att: int = 8,
            no_split_lr: bool = False, pair_join: str = 'cat',
            max_pair_distance: int | None = None,
            cpu_matrix_dtype: str = 'float32',
            num_paired_filters: tuple[int, ...] = (),
            paired_filter_size: tuple[int, ...] = (),
            num_hidden_units: tuple[int, ...] = (32,),
            dropout_rate: float = 0.0,
            dropout_rate_1d_cnn: float | None = None,
            dropout_rate_2d_cnn: float | None = None,
            dropout_rate_lstm: float | None = None,
            fc_dropout_rate: float = 0.0,
            stochastic_depth_1d: str | None = None,
            stochastic_depth_2d: str | None = None,
            exclude_diag: bool = True,
            n_out_paired_layers: int = 0, n_out_unpaired_layers: int = 0,
            resnet_every_n: int = 1,
            checkpoint_pair_cnn: bool = False,
            full_matrix_max_length: int | None = None,
            **kwargs) -> None:

        super(NeuralNet, self).__init__()

        self.no_split_lr = no_split_lr
        self.pair_join = pair_join
        if max_pair_distance is not None and max_pair_distance < 0:
            raise ValueError('max_pair_distance must be non-negative or None')
        self.max_pair_distance = max_pair_distance
        self.full_matrix_max_length = full_matrix_max_length
        self.cpu_matrix_dtype = cpu_matrix_dtype
        self.embedding = OneHotEmbedding() if embed_size == 0 else SparseEmbedding(embed_size)
        n_in = self.embedding.n_out

        # Parse stochastic depth strings
        sd_1d_probs = self._parse_stochastic_depth(stochastic_depth_1d, len(num_filters))
        sd_2d_probs = self._parse_stochastic_depth(stochastic_depth_2d, len(num_paired_filters))

        # Resolve dropout rates with fallback
        effective_1d_cnn_dropout = dropout_rate_1d_cnn if dropout_rate_1d_cnn is not None else dropout_rate
        effective_2d_cnn_dropout = dropout_rate_2d_cnn if dropout_rate_2d_cnn is not None else dropout_rate

        if num_transformer_layers==0:
            self.encoder = CNNLSTMEncoder(n_in,
                num_filters=num_filters, filter_size=filter_size, pool_size=pool_size, dilation=dilation, num_att=num_att,
                num_lstm_layers=num_lstm_layers, num_lstm_units=num_lstm_units, dropout_rate=dropout_rate,
                dropout_rate_1d_cnn=dropout_rate_1d_cnn, dropout_rate_lstm=dropout_rate_lstm,
                resnet_every_n=resnet_every_n, stochastic_depth_probs=sd_1d_probs)
        else:
            self.encoder = TransformerLayer(n_in, n_head=num_transformer_att,
                            n_hidden=num_transformer_hidden_units,
                            n_layers=num_transformer_layers, dropout=dropout_rate)
        n_in = self.encoder.n_out

        # 1d層からのシェイプ予測
        self.shape_head_1d = nn.Linear(n_in, 1)

        if self.pair_join != 'bilinear':
            self.transform2d = Transform2D(join=pair_join)

            n_in_paired = n_in // 2 if pair_join!='cat' else n_in
            if self.no_split_lr:
                n_in_paired *= 2

            self.fc_paired = PairedLayer(n_in_paired, n_out_paired_layers,
                                    filters=num_paired_filters, ksize=paired_filter_size,
                                    exclude_diag=exclude_diag,
                                    fc_layers=num_hidden_units, dropout_rate=effective_2d_cnn_dropout,
                                    fc_dropout_rate=fc_dropout_rate,
                                    paired_opt=kwargs['paired_opt'],
                                    resnet_every_n=resnet_every_n,
                                    checkpoint_pair_cnn=checkpoint_pair_cnn,
                                    stochastic_depth_probs=sd_2d_probs)
            if n_out_unpaired_layers > 0:
                self.fc_unpaired = UnpairedLayer(n_in, n_out_unpaired_layers,
                                        filters=num_paired_filters, ksize=paired_filter_size,
                                        fc_layers=num_hidden_units, dropout_rate=effective_1d_cnn_dropout,
                                        fc_dropout_rate=fc_dropout_rate,
                                        resnet_every_n=resnet_every_n,
                                        stochastic_depth_probs=sd_1d_probs)
            else:
                self.fc_unpaired = None

        else:
            n_in_paired = n_in // 2 if not self.no_split_lr else n_in
            self.bilinear = nn.Bilinear(n_in_paired, n_in_paired, n_out_paired_layers)
            self.linear = nn.Linear(n_in, n_out_unpaired_layers)

    @property
    def cpu_matrix_dtype(self):
        return self._cpu_matrix_dtype

    @cpu_matrix_dtype.setter
    def cpu_matrix_dtype(self, value):
        self._cpu_matrix_dtype = cpu_matrix_dtype_name(value)

    def use_full_matrix(self, length):
        return self.full_matrix_max_length is not None and length <= self.full_matrix_max_length

    def pair_distance(self, length):
        return None if self.use_full_matrix(length) else self.max_pair_distance

    def _pair_scores(self, x_enc):
        half_cpu = x_enc.device.type == 'cpu' and self.cpu_matrix_dtype == 'float16'
        if half_cpu:
            # Cast before expansion: never construct a full FP32 pair feature map.
            x_enc = x_enc.to(torch.float16)
        if self.no_split_lr:
            x_l, x_r = x_enc, x_enc
        else:
            x_l = x_enc[:, :, 0::2]
            x_r = x_enc[:, :, 1::2]
        x_r = x_r.flip(-1)

        distance = self.pair_distance(x_l.shape[1] - 1)
        banded = distance is not None and distance < x_l.shape[1] - 1
        infer_dense = not banded and not self.training and not torch.is_grad_enabled()
        context = torch.autocast('cpu', dtype=torch.float16) if half_cpu else nullcontext()
        with context:
            if self.pair_join != 'bilinear':
                small_cpu = (x_l.device.type == 'cpu' and x_l.shape[0] == 1
                             and x_l.shape[1] ** 2 <= _DENSE_CPU_MIN_CELLS)
                # A caller can re-enable individual Dropout layers for sampling.
                if infer_dense and not small_cpu and not any(m.training for m in self.fc_paired.modules()):
                    return self.fc_paired.infer_dense(self.transform2d, x_l, x_r)
                x_lr = self.transform2d(x_l, x_r, distance)
                if banded:
                    return self.fc_paired.forward_banded(x_lr, distance)
                return self.fc_paired(x_lr)
            # Bilinear is not among CPU autocast's automatically cast operators.
            if half_cpu:
                def bilinear(left, right):
                    return F.bilinear(left, right, self.bilinear.weight.to(torch.float16),
                                      self.bilinear.bias.to(torch.float16))
            else:
                bilinear = self.bilinear
            B, N, C = x_l.shape
            if banded:
                x_l, x_r, valid = banded_pairs(x_l, x_r, distance)
                return bilinear(x_l, x_r).masked_fill(
                    ~valid[None, :, :, None], 0)
            x_l = x_l.view(B, N, 1, C).expand(B, N, N, C)
            x_r = x_r.view(B, 1, N, C).expand(B, N, N, C)
            if infer_dense and B*N*N > _PAIR_TILE_CELLS:
                step = max(1, _PAIR_TILE_CELLS // (B*N))
                for start in range(0, N, step):
                    rows = slice(start, start + step)
                    tile = bilinear(x_l[:, rows].reshape(-1, C), x_r[:, rows].reshape(-1, C))
                    if start == 0:
                        output = tile.new_empty(B, N, N, tile.shape[-1])
                    output[:, rows].copy_(tile.view(B, -1, N, tile.shape[-1]))
                return output
            return bilinear(x_l.reshape(B*N*N, -1), x_r.reshape(B*N*N, -1)).view(B, N, N, -1)

    def forward(self, seq: list[str]):
        """Return pair/unpaired scores; long sequences keep pair scores packed."""
        device = next(self.parameters()).device
        x_embed = self.embedding(['0' + s for s in seq]).to(device)
        distance = self.pair_distance(x_embed.shape[-1] - 1)
        x_enc = self.encoder(x_embed, max_pair_distance=distance)
        score_paired = self._pair_scores(x_enc)
        if self.pair_join == 'bilinear':
            score_unpaired = self.linear(x_enc)
        else:
            score_unpaired = self.fc_unpaired(x_enc) if self.fc_unpaired is not None else None
        banded = distance is not None and distance < x_enc.shape[1] - 1
        if banded:
            dtype = torch.float16 if self.cpu_matrix_dtype == 'float16' else score_paired.dtype
            score_paired = score_paired.to(device='cpu', dtype=dtype)
            if score_unpaired is not None:
                score_unpaired = score_unpaired.to('cpu')
        return score_paired, score_unpaired

    def extract_features(self, seq: list[str]):
        """SHAPE予測用の特徴をまとめて返す (x_embed, x_enc, agg_2d)"""
        device = next(self.parameters()).device
        x_embed = self.embedding(['0' + s for s in seq]).to(device)
        distance = self.pair_distance(x_embed.shape[-1] - 1)
        x_enc = self.encoder(x_embed, max_pair_distance=distance)

        score_paired = self._pair_scores(x_enc)
        banded = distance is not None and distance < x_enc.shape[1] - 1
        if banded:
            # Same mean as the CPU square scores, including zero distant cells.
            accumulation = torch.float32 if score_paired.dtype == torch.float16 else score_paired.dtype
            agg_2d = score_paired.sum(dim=2, dtype=accumulation) / x_enc.shape[1]
        else:
            accumulation = torch.float32 if score_paired.dtype == torch.float16 else score_paired.dtype
            agg_2d = score_paired.mean(dim=2, dtype=accumulation)

        return x_embed, x_enc, agg_2d
    
    def predict_shape(self, seq: list[str]) -> torch.Tensor:
        """SHAPE予測 (デフォルトは embedding ヘッド。コメントアウトで切替)"""
        x_embed, x_enc, agg_2d = self.extract_features(seq)

        # --- [A] Embedding ベース ---
        # return self.shape_head_embed(x_embed.transpose(1, 2)).squeeze(-1)

        # --- [B] 1D Encoder ベース ---
        # return self.shape_head_1d(x_enc).squeeze(-1)

        # --- [C] 2D Pairwise ベース ---
        return self.shape_head_2d(agg_2d).squeeze(-1)

class NeuralNet1D(nn.Module):
    def __init__(self, embed_size: int = 0,
            num_filters: tuple[int, ...] = (96,),
            filter_size: tuple[int, ...] = (5,),
            dilation: int = 0,
            pool_size: tuple[int, ...] = (1,),
            num_lstm_layers: int = 0, num_lstm_units: int = 0, num_att: int = 0,
            num_transformer_layers: int = 0, num_transformer_hidden_units: int = 2048,
            num_transformer_att: int = 8,
            max_pair_distance: int | None = None,
            num_hidden_units: tuple[int, ...] = (32,),
            dropout_rate: float = 0.0,
            dropout_rate_1d_cnn: float | None = None,
            dropout_rate_lstm: float | None = None,
            fc_dropout_rate: float = 0.0,
            stochastic_depth_1d: str | None = None,
            n_out: int = 0,
            resnet_every_n: int = 1,
            **kwargs: dict[str, Any]) -> None:

        super(NeuralNet1D, self).__init__()

        if max_pair_distance is not None and max_pair_distance < 0:
            raise ValueError('max_pair_distance must be non-negative or None')
        self.max_pair_distance = max_pair_distance
        self.embedding = OneHotEmbedding() if embed_size == 0 else SparseEmbedding(embed_size)
        n_in = self.embedding.n_out

        # Parse stochastic depth string
        sd_1d_probs = NeuralNet._parse_stochastic_depth(stochastic_depth_1d, len(num_filters))

        if num_transformer_layers==0:
            self.encoder = CNNLSTMEncoder(n_in,
                num_filters=num_filters, filter_size=filter_size, pool_size=pool_size, dilation=dilation, num_att=num_att,
                num_lstm_layers=num_lstm_layers, num_lstm_units=num_lstm_units, dropout_rate=dropout_rate,
                dropout_rate_1d_cnn=dropout_rate_1d_cnn, dropout_rate_lstm=dropout_rate_lstm,
                resnet_every_n=resnet_every_n, stochastic_depth_probs=sd_1d_probs)
        else:
            self.encoder = TransformerLayer(n_in, n_head=num_transformer_att,
                            n_hidden=num_transformer_hidden_units,
                            n_layers=num_transformer_layers, dropout=dropout_rate)
        n_in = self.encoder.n_out
        self.fc = nn.Linear(n_in, n_out) if n_in != n_out else None

    def forward(self, seq: list[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        x: torch.Tensor
        x = self.embedding(['0' + s for s in seq]).to(device) # (B, 4, N)
        x = self.encoder(x, max_pair_distance=self.max_pair_distance)
        if self.fc is not None:
            x = self.fc(x)
        return x

    def predict_shape(self, seq: list[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        x_embed = self.embedding(['0' + s for s in seq]).to(device)   # (B, C_in, N)
        
        return self.shape_head_embed(x_embed.transpose(1, 2)).squeeze(-1)  # (B, N)
