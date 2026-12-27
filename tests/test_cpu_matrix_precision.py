"""CPU half pair features, native score/count storage, and precision switching."""
import argparse
import copy
import io
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from mxfold2 import interface
from mxfold2.common import Common
from mxfold2.fold.banded import band_indices, banded_group_norm
from mxfold2.fold.fold import AbstractFold
from mxfold2.fold.mix import MixedFold
from mxfold2.fold.mix_linfold import MixedLinFold
from mxfold2.fold.precision import PAIR_SCORES, PAIR_MATRICES
from mxfold2.fold.precision import cpu_half_conv2d, cpu_half_linear
from mxfold2.loss.shape_rank_loss import ShapeRankLoss
from mxfold2.predict import Predict
from mxfold2.train import Train
from test_banded_cpu import RejectSquareTensor
from test_banded_pairs import small_model
from test_pretrained_banded import pretrained_model


class BoundedFloatScratch(TorchDispatchMode):
    def __init__(self, limit=1 << 20):
        super().__init__()
        self.limit = limit

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            if isinstance(value, torch.Tensor) and value.dtype == torch.float32:
                if value.numel() > self.limit:
                    raise AssertionError(f'{func} created a full FP32 feature map: {value.shape}')
        return result


class CPUPrecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        interface.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        interface.set_num_threads(cls.threads)

    def test_cli_aliases_configuration_and_validation(self):
        parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        sub = parser.add_subparsers()
        Predict.add_args(sub)
        Train.add_args(sub)
        for command in ('predict', 'train'):
            for value in ('float16', 'fp16', 'float32', 'fp32'):
                with self.subTest(command=command, value=value):
                    args = parser.parse_args([command, 'unused', '--cpu-matrix-dtype', value])
                    model, config = Common().build_model(args)
                    expected = 'float16' if value.endswith('16') else 'float32'
                    self.assertEqual(model.zuker.net.cpu_matrix_dtype, expected)
                    self.assertEqual(config['cpu_matrix_dtype'], expected)
                    with tempfile.TemporaryDirectory() as directory:
                        filename = str(Path(directory) / 'model.conf')
                        Train().save_config(filename, config)
                        restored = parser.parse_args(['predict', '@' + filename, 'unused'])
                        self.assertEqual(restored.cpu_matrix_dtype, expected)
        self.assertEqual(parser.parse_args(['predict', 'unused']).cpu_matrix_dtype, 'float32')
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            parser.parse_args(['predict', 'unused', '--cpu-matrix-dtype', 'int8'])
        with self.assertRaisesRegex(ValueError, 'float16 or float32'):
            small_model(cpu_matrix_dtype='bfloat16')

    def test_cli_predict_loads_existing_checkpoint_with_half_cpu_matrices(self):
        from mxfold2.__main__ import main
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            fasta = Path(directory) / 'test.fa'
            fasta.write_text('>cpu-half\nGGGAAACCC\n')
            argv = ['mxfold2', 'predict', '@' + str(root / 'mxfold2/models/TrainSetAB.conf'),
                    '--fold', 'LinFold', '--max-pair-distance', '4',
                    '--cpu-matrix-dtype', 'float16', str(fasta)]
            output = io.StringIO()
            threads = torch.get_num_threads()
            try:
                with patch.object(sys, 'argv', argv), patch('sys.stdout', output):
                    main()
            finally:
                torch.set_num_threads(threads)
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[:2], ['>cpu-half', 'GGGAAACCC'])
            self.assertEqual(len(lines[2].split()[0]), 9)

    def test_chunked_half_normalization_matches_float_reference_and_gradients(self):
        torch.manual_seed(5)
        # More than one chunk; large invalid values must not affect statistics.
        valid = band_indices(4097, 16, 'cpu')[2]
        x = torch.randn(2, 8, 4097, 33).half().requires_grad_()
        with torch.no_grad():
            x[:, :, ~valid] = 30000
        reference_x = x.detach().float().requires_grad_()
        norm = torch.nn.GroupNorm(1, 8)
        reference_norm = copy.deepcopy(norm)
        dy = torch.randn_like(x)
        saved = []
        with BoundedFloatScratch(), torch.autograd.graph.saved_tensors_hooks(
                lambda value: (saved.append((value.dtype, value.numel())) or value), lambda value: value):
            actual = banded_group_norm(x, valid, norm)
            grads = torch.autograd.grad(actual, (x, norm.weight, norm.bias), dy)
        expected = banded_group_norm(reference_x, valid, reference_norm)
        expected_grads = torch.autograd.grad(expected,
                                            (reference_x, reference_norm.weight, reference_norm.bias), dy.float())
        torch.testing.assert_close(actual.float(), expected, rtol=.001, atol=.002)
        for a, b in zip(grads, expected_grads):
            torch.testing.assert_close(a.float(), b, rtol=.003, atol=.003)
        self.assertFalse(any(dtype == torch.float32 and size > 1 << 20 for dtype, size in saved))
        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(actual[:, :, ~valid].count_nonzero(), 0)
        # Affine-free normalization and a high dynamic range also work.
        with torch.no_grad():
            high = (torch.rand(1, 2, 17, 5) * 20000 - 10000).half()
            y = banded_group_norm(high, band_indices(17, 2, 'cpu')[2], torch.nn.GroupNorm(1, 2, affine=False))
            self.assertTrue(torch.isfinite(y).all())

    def test_tiled_convolution_and_linear_match_full_float_reference_including_gradients(self):
        torch.manual_seed(8)
        for kernel in ((3, 5), (1, 1)):
            for bias_enabled in (False, True):
                with self.subTest(kernel=kernel, bias=bias_enabled):
                    x = torch.randn(2, 4, 23, 11).half().requires_grad_()
                    weight = torch.randn(6, 4, *kernel, requires_grad=True)
                    bias = torch.randn(6, requires_grad=True) if bias_enabled else None
                    rx, rw = x.detach().float().requires_grad_(), weight.detach().requires_grad_()
                    rb = bias.detach().requires_grad_() if bias_enabled else None
                    padding = tuple(k // 2 for k in kernel)
                    dy = torch.randn(2, 6, 23, 11).half()
                    inputs = (x, weight, bias) if bias_enabled else (x, weight)
                    reference_inputs = (rx, rw, rb) if bias_enabled else (rx, rw)
                    # Force many tile boundaries and reject whole-map FP32 copies.
                    with patch('mxfold2.fold.precision._CPU_TILE_ELEMENTS', 256), BoundedFloatScratch(1024):
                        out = cpu_half_conv2d(x, weight, bias, padding)
                        gradients = torch.autograd.grad(out, inputs, dy)
                    reference = torch.nn.functional.conv2d(rx, rw, rb, padding=padding).half()
                    expected_gradients = torch.autograd.grad(reference, reference_inputs, dy)
                    torch.testing.assert_close(out, reference, rtol=.002, atol=.002)
                    for actual, expected in zip(gradients, expected_gradients):
                        torch.testing.assert_close(actual.float(), expected.float(), rtol=.003, atol=.003)
        layer = torch.nn.Linear(7, 3)
        x = torch.randn(2, 11, 7).half().requires_grad_()
        out = cpu_half_linear(x, layer)
        expected = torch.nn.functional.linear(x.float(), layer.weight, layer.bias).half()
        torch.testing.assert_close(out, expected, rtol=.001, atol=.001)

    def test_precision_switch_preserves_weights_and_restores_exact_float32_results(self):
        model, checkpoint = pretrained_model(distance=32)
        sequences = ['GGGAAACCC', 'GCGAAACGC' * 10]
        with torch.no_grad():
            baseline = [model([seq]) for seq in sequences]
            model.zuker.net.cpu_matrix_dtype = torch.float16
            for seq in sequences:
                output = model([seq], return_count=True)
                pos = output[3][0]['positional']
                for name in PAIR_MATRICES:
                    self.assertEqual(pos[name].dtype, torch.float16, name)
                self.assertEqual(pos['score_internal_explicit'].dtype, torch.float32)
                self.assertTrue(torch.isfinite(output[0]).all())
            model.zuker.net.cpu_matrix_dtype = 'fp32'
            for seq, original in zip(sequences, baseline):
                restored = model([seq])
                torch.testing.assert_close(restored[0], original[0], rtol=0, atol=0)
                self.assertEqual(restored[1:], original[1:])
        for name, tensor in checkpoint.items():
            self.assertTrue(torch.equal(model.state_dict()[name], tensor), name)

    def test_pair_joins_heads_noise_and_backward_keep_half_storage(self):
        sequence = 'GCGAAACGC' * 3
        for join in ('cat', 'add', 'mul', 'bilinear'):
            for head in ('symmetric', 'fixed', '0_1_1'):
                for distance in (None, 0, 4):
                    with self.subTest(join=join, head=head, distance=distance):
                        model = small_model(MixedLinFold, pair_join=join, paired_opt=head,
                                            max_pair_distance=distance, cpu_matrix_dtype='float16')
                        result = model([sequence], return_count=True, perturb=.1)
                        result[0].sum().backward()
                        pos = result[3][0]['positional']
                        for name in PAIR_MATRICES:
                            self.assertEqual(pos[name].dtype, torch.float16, name)
                        self.assertTrue(torch.isfinite(result[0]).all())
                        self.assertTrue(all(torch.isfinite(p.grad).all()
                                            for p in model.parameters() if p.grad is not None))
                        if distance is not None:
                            valid = band_indices(len(sequence) + 1, distance, 'cpu')[2]
                            self.assertEqual(pos['score_helix_stacking'][~valid].count_nonzero(), 0)

    def test_native_half_scores_match_rounded_float32_reference_and_counts_update_in_place(self):
        sequence = 'GCGAAACGC' * 2
        partners = [[0, 9, 8, 7, 0, 0, 0, 3, 2, 1, 18, 17, 16, 0, 0, 0, 12, 11, 10]]
        for cls in (MixedFold, MixedLinFold):
            for distance in (None, 3, 8, 9):
                with self.subTest(cls=cls.__name__, distance=distance), torch.no_grad():
                    model = small_model(cls, max_pair_distance=distance, cpu_matrix_dtype='float16')
                    half = model.make_param([sequence])
                    float_params = copy.deepcopy(half)
                    float_params[0]['positional']['cpu_matrix_dtype'] = 'float32'
                    for name in PAIR_SCORES:
                        float_params[0]['positional'][name] = float_params[0]['positional'][name].float()
                    reference = model([sequence], param=float_params, return_count=True, constraint=partners)
                    actual = model([sequence], param=half, return_count=True, constraint=partners)
                    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
                    self.assertEqual(actual[1:3], reference[1:3])
                    for name in PAIR_SCORES:
                        count = 'count_' + name[6:]
                        torch.testing.assert_close(actual[3][0]['positional'][count].float(),
                                                   reference[3][0]['positional'][count], rtol=0, atol=0)
                    # Reusing returned counts must not materialize FP32 copies.
                    reused = AbstractFold.copy_param_to_cpu(actual[3][0]['positional'])
                    for name in PAIR_MATRICES:
                        self.assertEqual(reused[name].data_ptr(), actual[3][0]['positional'][name].data_ptr())

    def test_native_strided_half_arrays_and_readonly_counts(self):
        sequence = 'GGGAAACCC'
        model = small_model(MixedLinFold, cpu_matrix_dtype='float16')
        with torch.no_grad():
            param = model.make_param_on_cpu(model.make_param([sequence])[0])
        positional = param['positional']
        original_counts = {}
        for name in PAIR_SCORES:
            positional[name] = positional[name].numpy()[::-1, ::-1]
            positional[name].flags.writeable = False
            count_name = 'count_' + name[6:]
            count = torch.zeros(10, 20, dtype=torch.float16)[:, ::2]
            original_counts[count_name] = count
            positional[count_name] = count
        model.fold_wrapper.compute_viterbi(sequence, param, constraint=[0, 9, 8, 7, 0, 0, 0, 3, 2, 1])
        model.fold_wrapper.traceback_viterbi()
        self.assertGreater(sum(float(t.sum()) for t in original_counts.values()), 0)
        self.assertTrue(all(t.dtype == torch.float16 for t in original_counts.values()))
        positional['count_basepair'] = np.zeros((10, 10), dtype=np.float16)
        positional['count_basepair'].flags.writeable = False
        with self.assertRaises((ValueError, RuntimeError)):
            model.fold_wrapper.compute_viterbi(sequence, param)

    def test_half_partition_function_matches_rounded_float32_reference(self):
        sequence = 'GCGAAACGC' * 2
        model = small_model(MixedLinFold, max_pair_distance=3, beam_size=4,
                            cpu_matrix_dtype='float16', max_helix_length=2)
        with torch.no_grad():
            half = model.make_param([sequence])
            reference_param = copy.deepcopy(half)
            reference_param[0]['positional']['cpu_matrix_dtype'] = 'float32'
            for name in PAIR_SCORES:
                reference_param[0]['positional'][name] = reference_param[0]['positional'][name].float()
            actual = model([sequence], param=half, return_partfunc=True)
            reference = model([sequence], param=reference_param, return_partfunc=True)
        torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
        self.assertEqual(actual[1:], reference[1:])

    def test_native_half_boundaries_and_fractional_counts(self):
        sequence = 'GGGAAACCC'
        constraint = [[0, 9, 0, 0, 0, 0, 0, 0, 0, 1]]
        model = small_model(MixedLinFold, cpu_matrix_dtype='float16',
                            weight_turner=0., weight_positional=1.)
        model.count_weight_positional = .3
        with torch.no_grad():
            param = model.make_param([sequence])
            for name, value in param[0]['positional'].items():
                if name.startswith('score_'):
                    value.zero_()
            words = np.array([0, 1, 2, 511, 1023, 1024, 1025, 15360, 15361,
                              31743, 32768, 32769, 33791, 33792, 48128, 64511], dtype=np.uint16)
            for value in words.view(np.float16):
                with self.subTest(value=value):
                    param[0]['positional']['score_basepair'][1, 9] = float(value)
                    out = model([sequence], param=param, return_count=True, constraint=constraint)
                    self.assertEqual(float(out[0][0]), float(value))
                    self.assertEqual(float(out[3][0]['positional']['count_basepair'][1, 9]),
                                     float(np.float16(.3)))

    def test_implicit_mle_backward_with_half_counts(self):
        model = small_model(MixedLinFold, max_pair_distance=8, cpu_matrix_dtype='float16')
        sequence = 'GCGAAACGC' * 2
        target = torch.tensor([-999.] + [.8] * 3 + [.05] * 3 + [.8] * 3
                              + [.05] * 3 + [.8] * 3 + [.05] * 3)
        loss = ShapeRankLoss(model, objective='mann_whitney', perturb=.1, nu=10.,
                             normalization='rms', difference_mode='central')([sequence], [target]).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        grad = model.zuker.net.fc_paired.conv[0][0].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum(), 0)

    def test_training_dropout_and_stochastic_depth_do_not_promote_pair_maps(self):
        torch.manual_seed(16)
        model = small_model(MixedLinFold, max_pair_distance=8, cpu_matrix_dtype='float16',
                            stochastic_depth_2d='0.8', dropout_rate=.2, fc_dropout_rate=.2).train()
        output = model(['GCGAAACGC' * 2], return_count=True, perturb=.1)
        output[0].sum().backward()
        for name in PAIR_MATRICES:
            self.assertEqual(output[3][0]['positional'][name].dtype, torch.float16)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_half_pair_feature_aggregation_works_with_float32_shape_head(self):
        for distance in (None, 3):
            with self.subTest(distance=distance):
                model = small_model(max_pair_distance=distance, cpu_matrix_dtype='float16')
                _, _, aggregate = model.zuker.net.extract_features(['GCGAAACGC' * 2])
                self.assertEqual(aggregate.dtype, torch.float32)
                head = torch.nn.Linear(3, 1)
                head(aggregate).square().mean().backward()
                grad = model.zuker.net.fc_paired.conv[0][0].weight.grad
                self.assertTrue(torch.isfinite(grad).all())

    def test_long_pretrained_inference_stays_packed_and_half(self):
        length, distance = 1024, 8
        model, state = pretrained_model(distance=distance, beam=32)
        model.zuker.net.cpu_matrix_dtype = 'float16'
        sequence = ('GCGAAACGC' * (length // 9 + 1))[:length]
        with torch.no_grad(), RejectSquareTensor(length + 1):
            output = model([sequence], return_count=True)
        for name in PAIR_MATRICES:
            matrix = output[3][0]['positional'][name]
            self.assertEqual(matrix.dtype, torch.float16)
            self.assertEqual(matrix.shape, (length + 1, 2 * distance + 1))
            self.assertEqual(matrix.element_size(), 2)
        self.assertTrue(torch.isfinite(output[0]).all())
        self.assertEqual(len(output[1][0]), length)
        for name, tensor in state.items():
            self.assertTrue(torch.equal(model.state_dict()[name], tensor), name)


if __name__ == '__main__':
    unittest.main()
