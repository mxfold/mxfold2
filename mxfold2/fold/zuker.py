from __future__ import annotations

from typing import Any, Optional, cast

import torch
import torch.nn as nn

from mxfold2 import interface
from mxfold2.fold.fold import AbstractFold
from mxfold2.fold.layers import LengthLayer, NeuralNet
from .banded import banded_interval_sum, mask_pair_padding


class ZukerFold(AbstractFold):
    def __init__(self, max_helix_length: int = 30, **kwargs) -> None:
        super(ZukerFold, self).__init__(interface.ZukerPositionalWrapper())

        exclude_diag = True # default
        model_type = 'C' # default
        if model_type == "S":
            n_out_paired_layers = 1
            n_out_unpaired_layers = 1
        elif model_type == "M":
            n_out_paired_layers = 2
            n_out_unpaired_layers = 1
        elif model_type == "L":
            n_out_paired_layers = 5
            n_out_unpaired_layers = 4
        elif model_type == "C":
            n_out_paired_layers = 3
            n_out_unpaired_layers = 0
            exclude_diag = False
        elif model_type == "4":
            n_out_paired_layers = 4
            n_out_unpaired_layers = 0
            exclude_diag = False
            kwargs['paired_opt'] = 'symmetric'
        else:
            raise(RuntimeError("not implemented"))

        self.model_type = model_type
        self.max_helix_length = max_helix_length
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

    def forward(self, seq: list[str], **kwargs: dict[str, Any]):
        return super(ZukerFold, self).forward(seq, max_helix_length=self.max_helix_length, **kwargs)


    def make_param(self, seq: list[str], perturb: float = 0.) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
                        score_lengths: dict[str, torch.Tensor], perturb: float, use_gumbel: bool = False) -> list[dict[str, Any]]:
        device = score_paired.device
        score_lengths = {k: p.to(device) for k, p in score_lengths.items()}
        B, N, width, _ = score_paired.shape
        distance = self.net.max_pair_distance
        banded = distance is not None and distance < N - 1

        if perturb > 0.:
            if use_gumbel:
                noise_paired = torch.distributions.Gumbel(0, 1).sample(score_paired.shape)
                score_paired = score_paired + noise_paired.to(device=device, dtype=score_paired.dtype) * perturb
                if score_unpaired is not None:
                    noise_unpaired = torch.distributions.Gumbel(0, 1).sample(score_unpaired.shape)
                    score_unpaired = score_unpaired + noise_unpaired.to(device=device, dtype=score_unpaired.dtype) * perturb
                    pass
            else:
                score_paired = score_paired + torch.normal(0., perturb, size=score_paired.shape, device=device, dtype=score_paired.dtype)
                if score_unpaired is not None:
                    score_unpaired = score_unpaired + torch.normal(0., perturb, size=score_unpaired.shape, device=device, dtype=score_unpaired.dtype)

        if banded and perturb > 0.:
            score_paired = mask_pair_padding(score_paired, distance)

        def unpair_interval(su: torch.Tensor) -> torch.Tensor:
            if banded:
                return banded_interval_sum(su, distance)
            su = su.view(B, 1, N)
            su = torch.bmm(torch.ones(B, N, 1).to(device), su)
            su = torch.bmm(torch.triu(su), torch.triu(torch.ones_like(su)))
            return su

        if self.model_type == "S":
            score_basepair = score_paired[:, :, :, 0] # (B, N, N)
            assert(score_unpaired is not None)
            score_unpaired = unpair_interval(score_unpaired)
            score_helix_stacking = score_paired.new_zeros((B, N, width))
            score_mismatch_external = score_helix_stacking
            score_mismatch_internal = score_helix_stacking
            score_mismatch_multi = score_helix_stacking
            score_mismatch_hairpin = score_helix_stacking
            score_base_hairpin = score_unpaired
            score_base_internal = score_unpaired
            score_base_multi = score_unpaired
            score_base_external = score_unpaired

        elif self.model_type == "M":
            score_basepair = score_paired.new_zeros((B, N, width))
            score_helix_stacking = score_paired[:, :, :, 0] # (B, N, N)
            score_mismatch_external = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_internal = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_multi = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_hairpin = score_paired[:, :, :, 1] # (B, N, N)
            assert(score_unpaired is not None)
            score_unpaired = unpair_interval(score_unpaired)
            score_base_hairpin = score_unpaired
            score_base_internal = score_unpaired
            score_base_multi = score_unpaired
            score_base_external = score_unpaired

        elif self.model_type == "L":
            score_basepair = score_paired.new_zeros((B, N, width))
            score_helix_stacking = score_paired[:, :, :, 0] # (B, N, N)
            score_mismatch_external = score_paired[:, :, :, 1] # (B, N, N)
            score_mismatch_internal = score_paired[:, :, :, 2] # (B, N, N)
            score_mismatch_multi = score_paired[:, :, :, 3] # (B, N, N)
            score_mismatch_hairpin = score_paired[:, :, :, 4] # (B, N, N)
            assert(score_unpaired is not None)
            score_base_hairpin = unpair_interval(score_unpaired[:, :, 0])
            score_base_internal = unpair_interval(score_unpaired[:, :, 1])
            score_base_multi = unpair_interval(score_unpaired[:, :, 2])
            score_base_external = unpair_interval(score_unpaired[:, :, 3])

        elif self.model_type == 'C':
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

        else:
            raise(RuntimeError("not implemented"))

        if perturb > 0.:
            score_lengths = { f: p + torch.normal(0., perturb, size=p.shape, device=device) for f, p in score_lengths.items() }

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
