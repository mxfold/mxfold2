from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from .attention import local_transformer_layer


class TransformerLayer(nn.Module):
    def __init__(self, n_in: int, n_head: int, n_hidden: int, n_layers: int, dropout: float = 0.5) ->None:
        super(TransformerLayer, self).__init__()
        self.pos_encoder = PositionalEncoding(n_in, dropout, max_len=1000)
        encoder_layers = TransformerEncoderLayer(n_in, n_head, n_hidden, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, n_layers, nn.LayerNorm(n_in))
        self.n_in = self.n_out = n_in

    def forward(self, x: torch.Tensor, max_pair_distance: int | None = None) -> torch.Tensor: # (B, C, N)
        x = x.permute(2, 0, 1) # (N, B, C)
        x = x * math.sqrt(self.n_in)
        x = self.pos_encoder(x)
        if max_pair_distance is not None and max_pair_distance < x.shape[0] - 1:
            for layer in self.transformer_encoder.layers:
                x = local_transformer_layer(layer, x, max_pair_distance)
            if self.transformer_encoder.norm is not None:
                x = self.transformer_encoder.norm(x)
        else:
            x = self.transformer_encoder(x)
        return x.permute(1, 0, 2) # (B, N, C)


class PositionalEncoding(nn.Module):
    pe: torch.Tensor

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor: # (N, B, C)
        length = x.shape[0]
        pe = self.pe[:length, :]
        if length > self.pe.shape[0]:
            # Extend positional values without resizing the checkpoint buffer.
            # This keeps old state_dict shapes compatible after long inputs.
            start = self.pe.shape[0]
            channels = self.pe.shape[-1]
            # The checkpoint buffer was generated in float32 before any
            # model.half()/double() conversion. Use the same precision here,
            # also avoiding overflowing half-precision position indices.
            positions = torch.arange(start, length, device=self.pe.device,
                                     dtype=torch.float32)[:, None]
            frequencies = torch.exp(torch.arange(0, channels, 2, device=self.pe.device,
                                                dtype=torch.float32)
                                    * (-math.log(10000.0) / channels))
            tail = torch.zeros((length - start, 1, channels), device=self.pe.device,
                               dtype=torch.float32)
            tail[:, 0, 0::2] = torch.sin(positions * frequencies)
            tail[:, 0, 1::2] = torch.cos(positions * frequencies)
            pe = torch.cat((self.pe, tail.to(self.pe.dtype)), dim=0)
        x = x + pe
        return self.dropout(x)
