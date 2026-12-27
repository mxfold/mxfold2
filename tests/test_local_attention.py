"""Exact local attention and linear forward/backward work with old weights."""
import argparse
import copy
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from mxfold2 import interface
from mxfold2.common import Common
from mxfold2.fold.attention import local_self_attention
from mxfold2.fold.layers import CNNLSTMEncoder, NeuralNet1D
from mxfold2.fold.mix_linfold import MixedLinFold
from mxfold2.fold.transformer import PositionalEncoding, TransformerLayer
from mxfold2.predict import Predict
from test_banded_cpu import RejectSquareTensor
from test_banded_pairs import small_model


def dense_local_attention(attention, x, distance):
    axis = 1 if attention.batch_first else 0
    positions = torch.arange(x.shape[axis], device=x.device)
    excluded = (positions[:, None] - positions[None, :]).abs() > distance
    return attention(x, x, x, attn_mask=excluded, need_weights=True)[0]


class TensorWork(TorchDispatchMode):
    """Count exposed tensor work in both passes, including slice backward."""
    def __init__(self):
        super().__init__()
        self.elements = 0
        self.operations = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.operations += 1
        self.elements += sum(t.numel() for t in tree_flatten(result)[0]
                             if isinstance(t, torch.Tensor))
        return result


class LocalAttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        interface.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        interface.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(12)

    def test_output_and_gradients_match_dense_window_mask(self):
        for batch_first in (False, True):
            for length, distance in ((23, 0), (23, 3), (21, 6), (263, 128)):
                with self.subTest(batch_first=batch_first, length=length, distance=distance):
                    model = torch.nn.MultiheadAttention(8, 2, dropout=0.,
                                                        batch_first=batch_first).double()
                    reference = copy.deepcopy(model)
                    shape = (2, length, 8) if batch_first else (length, 2, 8)
                    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
                    expected_x = x.detach().clone().requires_grad_(True)
                    actual = local_self_attention(model, x, distance)
                    expected = dense_local_attention(reference, expected_x, distance)
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                    weights = torch.randn_like(actual)
                    (actual * weights).sum().backward()
                    (expected * weights).sum().backward()
                    torch.testing.assert_close(x.grad, expected_x.grad, rtol=1e-9, atol=1e-9)
                    for p, q in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-9)

    def test_distant_positions_have_no_effect_or_gradient(self):
        distance, position, length = 2, 14, 25
        attention = torch.nn.MultiheadAttention(8, 2, dropout=0.).double().eval()
        x = torch.randn(length, 1, 8, dtype=torch.float64, requires_grad=True)
        actual = local_self_attention(attention, x, distance)
        modified = x.detach().clone()
        modified[:position - distance] += 1000.
        modified[position + distance + 1:] -= 1000.
        changed = local_self_attention(attention, modified, distance)
        torch.testing.assert_close(actual[position], changed[position], rtol=0, atol=0)
        actual[position].sum().backward()
        outside = (torch.arange(length) - position).abs() > distance
        self.assertEqual(x.grad[outside].count_nonzero(), 0)
        self.assertGreater(x.grad[~outside].abs().sum(), 0.)

    def test_cnn_lstm_encoder_matches_masked_reference(self):
        model = CNNLSTMEncoder(4, num_filters=(8,), filter_size=(3,), pool_size=(1,),
                               num_lstm_layers=1, num_lstm_units=4, num_att=2,
                               dropout_rate=0.).double().eval()
        reference = copy.deepcopy(model)
        x = torch.randn(2, 4, 23, dtype=torch.float64)
        actual = model(x, max_pair_distance=3)
        original_forward = reference.att.forward

        def masked_forward(query, key, value, **kwargs):
            pos = torch.arange(query.shape[0])
            kwargs['attn_mask'] = (pos[:, None] - pos[None, :]).abs() > 3
            return original_forward(query, key, value, **kwargs)

        with patch.object(reference.att, 'forward', side_effect=masked_forward):
            expected = reference(x)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_transformer_output_and_gradients_match_masked_encoder(self):
        for pre_norm in (False, True):
            with self.subTest(pre_norm=pre_norm):
                model = TransformerLayer(8, 2, 16, 2, dropout=0.).double().eval()
                for layer in model.transformer_encoder.layers:
                    layer.norm_first = pre_norm
                reference = copy.deepcopy(model)
                x = torch.randn(2, 8, 23, dtype=torch.float64, requires_grad=True)
                y = x.detach().clone().requires_grad_(True)
                actual = model(x, max_pair_distance=3)
                encoded = reference.pos_encoder(y.permute(2, 0, 1) * math.sqrt(8))
                positions = torch.arange(23)
                excluded = (positions[:, None] - positions[None, :]).abs() > 3
                expected = reference.transformer_encoder(encoded, mask=excluded).permute(1, 0, 2)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                weights = torch.randn_like(actual)
                (actual * weights).sum().backward()
                (expected * weights).sum().backward()
                torch.testing.assert_close(x.grad, y.grad, rtol=1e-9, atol=1e-9)
                for p, q in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-9)

    def test_transformer_eval_uses_local_path_with_fused_attention_disabled(self):
        model = TransformerLayer(8, 2, 16, 2, dropout=0.).eval()
        # This also guards eval/no_grad, where PyTorch may use fused layers.
        with torch.no_grad(), patch.object(model.transformer_encoder, 'forward',
                                           side_effect=AssertionError('global encoder used')):
            for layer in model.transformer_encoder.layers:
                with patch.object(layer.self_attn, 'forward',
                                  side_effect=AssertionError('global MHA used')):
                    output = model(torch.randn(1, 8, 31), max_pair_distance=3)
                    self.assertEqual(output.shape, (1, 31, 8))

    def test_attention_forward_and_backward_work_scales_linearly(self):
        work, saved = [], []
        for length in (256, 512):
            attention = torch.nn.MultiheadAttention(8, 2, dropout=0.)
            x = torch.randn(length, 1, 8, requires_grad=True)
            tape = []
            stats = TensorWork()
            with stats, RejectSquareTensor(length), torch.autograd.graph.saved_tensors_hooks(
                    lambda tensor: (tape.append(tensor.numel()), tensor)[1], lambda tensor: tensor):
                output = local_self_attention(attention, x, 3)
                output.square().sum().backward()
            work.append(stats.elements)
            saved.append(sum(tape))
        self.assertLess(work[1], 2.25 * work[0])
        self.assertLess(saved[1], 2.25 * saved[0])

    def test_full_model_attention_variants_keep_linear_storage_through_backward(self):
        for transformer in (False, True):
            saved = []
            for length in (127, 255):
                with self.subTest(transformer=transformer, length=length):
                    options = dict(num_att=2, num_lstm_layers=1, num_lstm_units=4)
                    if transformer:
                        options = dict(num_transformer_layers=2,
                                       num_transformer_att=2, num_transformer_hidden_units=16)
                    model = small_model(MixedLinFold, max_pair_distance=3, beam_size=8, **options)
                    sequence = ('GCGAAACGC' * (length // 9 + 1))[:length]
                    tape = []
                    with RejectSquareTensor(length + 1), torch.autograd.graph.saved_tensors_hooks(
                            lambda tensor: (tape.append(tensor.numel()), tensor)[1], lambda tensor: tensor):
                        output = model([sequence], return_count=True, perturb=.1)
                        output[0].sum().backward()
                    self.assertTrue(torch.isfinite(output[0]).all())
                    self.assertLessEqual(model.fold_wrapper.storage_stats()['max_beam'], 8)
                    saved.append(sum(tape))
            self.assertLess(saved[1], 2.25 * saved[0])

    def test_short_sequences_are_bit_identical_including_transformer(self):
        for transformer in (False, True):
            with self.subTest(transformer=transformer):
                options = dict(num_att=2, num_lstm_layers=1, num_lstm_units=4)
                if transformer:
                    options = dict(num_transformer_layers=2,
                                   num_transformer_att=2, num_transformer_hidden_units=16)
                model = small_model(MixedLinFold, **options)
                x = model(['GGGAAACCC'])
                model.zuker.net.max_pair_distance = 32
                y = model(['GGGAAACCC'])
                torch.testing.assert_close(x[0], y[0], rtol=0, atol=0)
                self.assertEqual(x[1:], y[1:])

    def test_long_positional_encoding_preserves_checkpoint_shape(self):
        for dtype in (torch.float32, torch.float64, torch.float16):
            with self.subTest(dtype=dtype):
                positional = PositionalEncoding(8, dropout=0., max_len=1000).to(dtype)
                reference = PositionalEncoding(8, dropout=0., max_len=1201).to(dtype)
                actual = positional(torch.zeros(1201, 1, 8, dtype=dtype))
                expected = reference(torch.zeros(1201, 1, 8, dtype=dtype))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(positional.state_dict()['pe'].shape, (1000, 1, 8))
        half = PositionalEncoding(4, dropout=0., max_len=1000).half()
        self.assertTrue(torch.isfinite(half(torch.zeros(65537, 1, 4, dtype=torch.float16))).all())
        transformer = TransformerLayer(8, 2, 16, 1, dropout=0.).eval()
        with torch.no_grad(), RejectSquareTensor(1201):
            output = transformer(torch.randn(1, 8, 1201), max_pair_distance=3)
        self.assertEqual(output.shape, (1, 1201, 8))

    def test_dropout_training_is_finite_and_eval_is_deterministic(self):
        attention = torch.nn.MultiheadAttention(8, 2, dropout=.3)
        x = torch.randn(23, 2, 8, requires_grad=True)
        local_self_attention(attention, x, 3).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        attention.eval()
        a = local_self_attention(attention, x, 3)
        b = local_self_attention(attention, x, 3)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_one_dimensional_model_propagates_attention_distance(self):
        for transformer in (False, True):
            with self.subTest(transformer=transformer):
                model = NeuralNet1D(num_filters=(8,), filter_size=(3,), pool_size=(1,),
                                    num_att=2, num_transformer_layers=1 if transformer else 0,
                                    num_transformer_att=2, num_transformer_hidden_units=16,
                                    max_pair_distance=3, n_out=1).eval()
                with RejectSquareTensor(128):
                    output = model(['A' * 127])
                self.assertEqual(output.shape, (1, 128, 1))

    def test_pretrained_long_sequence_matches_dense_window_reference(self):
        root = Path(__file__).resolve().parents[1]
        parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        Predict.add_args(parser.add_subparsers())
        args = parser.parse_args(['predict', '@' + str(root / 'mxfold2/models/TrainSetAB.conf'),
                                  '--fold', 'LinFold', '--max-pair-distance', '8', 'unused.fa'])
        model, _ = Common().build_model(args)
        missing, unexpected = model.load_state_dict(torch.load(
            root / 'mxfold2/models/TrainSetAB.pth', map_location='cpu', weights_only=True), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all('.shape_head_' in key for key in missing))
        model.eval()
        sequence = 'GGAUGGAUGUCUGAGCGGUUGAAAGAGUCGGUCUUGAAAACCGAAGUAUUGAUAGGAAUACCGGGGGUUCGAAUCCCUCUCCAUCCG'
        with torch.no_grad():
            actual = model([sequence])
            with patch('mxfold2.fold.layers.local_self_attention', side_effect=dense_local_attention):
                expected = model([sequence])
        torch.testing.assert_close(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA GPU required')
    def test_cuda_autocast_backward_and_linear_peak_memory(self):
        try:
            torch.empty(1, device='cuda')
        except RuntimeError as error:
            if 'out of memory' in str(error).lower():
                self.skipTest('CUDA runtime cannot initialize: no free GPU memory')
            raise
        attention = torch.nn.MultiheadAttention(32, 4, dropout=0.).cuda().eval()
        reference = copy.deepcopy(attention)
        x = torch.randn(65, 2, 32, device='cuda', requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        with torch.autocast('cuda', dtype=torch.float16):
            actual = local_self_attention(attention, x, 3)
            expected = dense_local_attention(reference, y, 3)
        torch.testing.assert_close(actual, expected, rtol=.01, atol=.002)
        actual.float().square().mean().backward()
        expected.float().square().mean().backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=.02, atol=1e-5)
        self.assertTrue(torch.isfinite(x.grad).all())
        del actual, expected, x, y, reference
        peaks = []
        for length in (4096, 8192):
            attention.zero_grad(set_to_none=True)
            x = torch.randn(length, 1, 32, device='cuda', requires_grad=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            output = local_self_attention(attention, x, 16)
            output.square().mean().backward()
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - baseline)
            del output, x
        self.assertLess(peaks[1], 2.75 * peaks[0])


if __name__ == '__main__':
    unittest.main()
