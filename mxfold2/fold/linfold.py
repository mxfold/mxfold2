from __future__ import annotations

from typing import Any, Optional, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import interface
from .fold import AbstractFold
from .layers import LengthLayer, NeuralNet
from .banded import mask_pair_padding


class LinFold(AbstractFold):
    def __init__(self, beam_size: int = 100, max_helix_length: int = 30, **kwargs: dict[str, Any]) -> None:
        cutoff = kwargs.get('full_matrix_max_length')
        if cutoff is not None and (cutoff < 0 or kwargs.get('max_pair_distance') is None):
            raise ValueError('Auto requires a non-negative full_matrix_max_length and max_pair_distance')
        if kwargs.get('max_pair_distance') is not None and beam_size <= 0:
            raise ValueError('Banded LinFold requires a positive beam_size for linear memory')
        super(LinFold, self).__init__(interface.LinFoldPositionalWrapper(beam_size=beam_size))

        self.max_helix_length = max_helix_length
        self.model_type = 'C'
        if self.model_type == "C":
            n_out_paired_layers = 3
            n_out_unpaired_layers = 0
            exclude_diag = False
        elif self.model_type == "4":
            n_out_paired_layers = 4
            n_out_unpaired_layers = 0
            exclude_diag = False
            kwargs['paired_opt'] = 'symmetric'

        self.net = NeuralNet(**kwargs, 
            n_out_paired_layers=n_out_paired_layers,
            n_out_unpaired_layers=n_out_unpaired_layers,
            exclude_diag=exclude_diag)

        self.fc_length = nn.ModuleDict({
            'score_hairpin_length': LengthLayer(31),
            'score_bulge_length': LengthLayer(31),
            'score_internal_length': LengthLayer(31),
            'score_internal_explicit': LengthLayer((5, 5)),
            'score_internal_symmetry': LengthLayer(16),
            'score_internal_asymmetry': LengthLayer(29),
            'score_helix_length': LengthLayer(31)
        })

        if 'additional_params' in kwargs and kwargs['additional_params']:
            self.fc_additional = nn.ParameterDict({
                'score_multi_base': nn.Parameter(torch.zeros(1, dtype=torch.float32)),
                'score_multi_paired': nn.Parameter(torch.zeros(1, dtype=torch.float32)),
                'score_external_paired': nn.Parameter(torch.zeros(1, dtype=torch.float32)),
            })
        else:
            self.fc_additional = { 
                'score_multi_base': torch.zeros(1, dtype=torch.float32),
                'score_multi_paired': torch.zeros(1, dtype=torch.float32),
                'score_external_paired': torch.zeros(1, dtype=torch.float32), 
            }


    def wrapper_for_length(self, length):
        if self.net.use_full_matrix(length):
            return interface.ZukerPositionalWrapper()
        return self.fold_wrapper

    def forward(self, seq: list[str], **kwargs: dict[str, Any]):
        return super(LinFold, self).forward(seq, max_helix_length=self.max_helix_length, **kwargs)


    def make_param(self, seq: list[str], perturb: float = 0.) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # Never pad a short sequence across the routing boundary. Keep each
        # score/count layout with its own example, including noisy/clean pairs.
        if self.net.full_matrix_max_length is not None and len({len(s) for s in seq}) > 1:
            parts = [self.make_param([s], perturb) for s in seq]
            if perturb > 0.:
                return ([p[0][0] for p in parts], [p[1][0] for p in parts])
            return [p[0] for p in parts]
        score_paired: torch.Tensor
        score_unpaired: Optional[torch.Tensor]
        score_paired, score_unpaired = self.net(seq)
        score_lengths = { f: cast(LengthLayer, self.fc_length[f]).make_param() for f in self.fc_length.keys() }
        if perturb > 0.:
            return ( self.make_param_helper(score_paired, score_unpaired, score_lengths, perturb),
                self.make_param_helper(score_paired, score_unpaired, score_lengths, 0.) )
        else:
            return self.make_param_helper(score_paired, score_unpaired, score_lengths, 0.)


    def make_param_helper(self, score_paired: torch.Tensor, score_unpaired: Optional[torch.Tensor],
                        score_lengths: dict[str, torch.Tensor], perturb: float) -> list[dict[str, Any]]:        
        device = score_paired.device
        score_lengths = {k: p.to(device) for k, p in score_lengths.items()}
        B, N, width, _ = score_paired.shape
        distance = self.net.pair_distance(N - 1)
        banded = distance is not None and distance < N - 1
        if perturb > 0.:
            score_paired = score_paired + torch.normal(0., perturb, size=score_paired.shape, device=device, dtype=score_paired.dtype)
            if score_unpaired is not None:
                score_unpaired = score_unpaired + torch.normal(0., perturb, size=score_unpaired.shape, device=device, dtype=score_unpaired.dtype)

        if banded and perturb > 0.:
            score_paired = mask_pair_padding(score_paired, distance)

        def unpair_interval(su: torch.Tensor) -> torch.Tensor:
            su = su.view(B, 1, N)
            su = torch.bmm(torch.ones(B, N, 1).to(device), su)
            su = torch.bmm(torch.triu(su), torch.triu(torch.ones_like(su)))
            return su

        if self.model_type == 'C':
            score_basepair = score_paired.new_zeros((B, N, width))
            score_helix_stacking = score_paired[:, :, :, 0] # (B, N, N)
            score_mismatch_external = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_internal = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_multi = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_hairpin = score_paired[:, :, :, 1] # (B, N, N)
            score_unpaired = score_paired[:, :, :, 2] # (B, N, N)
            score_base_hairpin = score_unpaired
            score_base_internal = score_unpaired
            score_base_multi = score_unpaired
            score_base_external = score_unpaired

        elif self.model_type == "4":
            score_basepair = score_paired.new_zeros((B, N, width))
            if banded:
                offsets = torch.arange(-distance, distance + 1, device=device)
                score_helix_stacking = score_paired[:, :, :, 0].masked_fill(offsets <= 0, 0)
                score_mismatch = (score_paired[:, :, :, 1].masked_fill(offsets <= 0, 0)
                                  + score_paired[:, :, :, 2].masked_fill(offsets >= 0, 0))
            else:
                score_helix_stacking = torch.triu(score_paired[:, :, :, 0], diagonal=1)
                score_mismatch = torch.triu(score_paired[:, :, :, 1], diagonal=1) + torch.tril(score_paired[:, :, :, 2], diagonal=-1)
            score_mismatch_external = score_mismatch # (B, N, N)
            score_mismatch_internal = score_mismatch # (B, N, N)
            score_mismatch_multi = score_mismatch # (B, N, N)
            score_mismatch_hairpin = score_mismatch# (B, N, N)
            score_unpaired = score_paired[:, :, :, 3] # (B, N, N)
            score_base_hairpin = score_unpaired
            score_base_internal = score_unpaired
            score_base_multi = score_unpaired
            score_base_external = score_unpaired

        # Zuker also perturbs length scores, while LinFold leaves them clean.
        if perturb > 0. and self.net.use_full_matrix(N - 1):
            score_lengths = {k: p + torch.normal(0., perturb, size=p.shape, device=device)
                             for k, p in score_lengths.items()}
        score_additional = {k: p.to(device) for k, p in self.fc_additional.items()}
        if perturb > 0. and isinstance(self.fc_additional, nn.ParameterDict):
            score_additional = { f: p + torch.normal(0., perturb, size=p.shape, device=device) for f, p in score_additional.items() }

        param = [ { 
            'score_basepair': score_basepair[i],
            'score_helix_stacking': score_helix_stacking[i],
            'score_mismatch_external': score_mismatch_external[i],
            'score_mismatch_hairpin': score_mismatch_hairpin[i],
            'score_mismatch_internal': score_mismatch_internal[i],
            'score_mismatch_multi': score_mismatch_multi[i],
            'score_base_hairpin': score_base_hairpin[i],
            'score_base_internal': score_base_internal[i],
            'score_base_multi': score_base_multi[i],
            'score_base_external': score_base_external[i],
            'score_hairpin_length': score_lengths['score_hairpin_length'],
            'score_bulge_length': score_lengths['score_bulge_length'],
            'score_internal_length': score_lengths['score_internal_length'],
            'score_internal_explicit': score_lengths['score_internal_explicit'],
            'score_internal_symmetry': score_lengths['score_internal_symmetry'],
            'score_internal_asymmetry': score_lengths['score_internal_asymmetry'],
            'score_helix_length': score_lengths['score_helix_length'],
            'score_multi_base': score_additional['score_multi_base'],
            'score_multi_paired': score_additional['score_multi_paired'],
            'score_external_paired': score_additional['score_external_paired'],
        } for i in range(B) ]

        if getattr(self.net, 'cpu_matrix_dtype', 'float32') == 'float16':
            for p in param:
                p['cpu_matrix_dtype'] = 'float16'
        if distance is not None:
            for p in param:
                p['max_pair_distance'] = distance
                if banded:
                    p['pair_bandwidth'] = distance
        return param
