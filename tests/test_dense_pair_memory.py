"""Check the dense inference path against the original full pair head."""
import argparse
import copy
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from test_banded_pairs import small_model
from mxfold2.common import Common
from mxfold2.predict import Predict
from mxfold2.train import Train


def dense_reference(net, encoded):
    half = net.cpu_matrix_dtype == 'float16'
    if half:
        encoded = encoded.half()
    left, right = ((encoded, encoded) if net.no_split_lr
                   else (encoded[..., ::2], encoded[..., 1::2]))
    right = right.flip(-1)
    context = torch.autocast('cpu', dtype=torch.float16) if half else nullcontext()
    with context:
        if net.pair_join != 'bilinear':
            return net.fc_paired(net.transform2d(left, right))
        batch, size, channels = left.shape
        x = left[:, :, None].expand(-1, -1, size, -1).reshape(-1, channels)
        y = right[:, None, :].expand(-1, size, -1, -1).reshape(-1, channels)
        values = F.bilinear(x, y, net.bilinear.weight.to(x), net.bilinear.bias.to(x))
        return values.view(batch, size, size, -1)


class RejectCombinedBranches(TorchDispatchMode):
    """The two CNN directions must never share a doubled dense batch."""
    def __init__(self, batch, channels, size):
        super().__init__()
        self.forbidden = (2 * batch, channels, size, size)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            if isinstance(value, torch.Tensor) and value.shape == self.forbidden:
                raise AssertionError(f'{func} allocated both dense branches {value.shape}')
        return result


class DensePairMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(21)

    @torch.no_grad()
    def test_all_heads_and_diagonals_match_dense_reference(self):
        for opt in ('0_1_1', 'fixed', 'symmetric'):
            net = small_model(paired_opt=opt).zuker.net
            for half in (False, True):
                net.cpu_matrix_dtype = 'float16' if half else 'float32'
                for exclude in (False, True):
                    net.fc_paired.exclude_diag = exclude
                    for batch in (1, 2):
                        with self.subTest(opt=opt, half=half, exclude=exclude, batch=batch):
                            encoded = torch.randn(batch, 8, 73).transpose(1, 2)
                            original = encoded.clone()
                            expected = dense_reference(net, encoded)
                            with RejectCombinedBranches(batch, 8, 73):
                                actual = net._pair_scores(encoded)
                            torch.testing.assert_close(encoded, original, rtol=0, atol=0)
                            torch.testing.assert_close(actual, expected)
                            # At the distance boundary the dummy base still fits.
                            net.max_pair_distance = 72
                            torch.testing.assert_close(net._pair_scores(encoded), actual,
                                                       rtol=0, atol=0)
                            net.max_pair_distance = None

    @torch.no_grad()
    def test_dropout_reenabled_for_sampling_preserves_both_directions(self):
        net = small_model(paired_opt='fixed', dropout_rate=.3).zuker.net
        net.fc_paired.conv[0][3].train()
        encoded = torch.randn(1, 71, 8)
        torch.manual_seed(7)
        expected = dense_reference(net, encoded)
        torch.manual_seed(7)
        torch.testing.assert_close(net._pair_scores(encoded), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_small_cpu_preserves_original_convolution_rounding(self):
        for opt in ('0_1_1', 'fixed'):
            net = small_model(paired_opt=opt, cpu_matrix_dtype='float16').zuker.net
            encoded = torch.randn(1, 19, 8)
            torch.testing.assert_close(net._pair_scores(encoded), dense_reference(net, encoded),
                                       rtol=0, atol=0)

    @torch.no_grad()
    def test_joins_and_residual_groups(self):
        encoded = torch.randn(2, 17, 8)
        for join in ('cat', 'add', 'mul', 'bilinear'):
            for split in (False, True):
                net = small_model(paired_opt='fixed', pair_join=join, no_split_lr=not split,
                                  num_paired_filters=(12, 8), resnet_every_n=2).zuker.net
                for dtype in ('float32', 'float16'):
                    with self.subTest(join=join, split=split, dtype=dtype):
                        net.cpu_matrix_dtype = dtype
                        with patch('mxfold2.fold.layers._PAIR_TILE_CELLS', 174):
                            torch.testing.assert_close(net._pair_scores(encoded),
                                                       dense_reference(net, encoded))

    @torch.no_grad()
    def test_large_odd_side_and_partial_last_tile(self):
        encoded = torch.randn(1, 257, 8)
        for opt in ('0_1_1', 'fixed', 'symmetric'):
            with self.subTest(opt=opt):
                net = small_model(paired_opt=opt, cpu_matrix_dtype='float16').zuker.net
                expected = dense_reference(net, encoded)
                with RejectCombinedBranches(1, 8, 257):
                    actual = net._pair_scores(encoded)
                torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA GPU required')
    @torch.no_grad()
    def test_cuda_autocast_with_float_residual(self):
        encoded = torch.randn(1, 129, 8, device='cuda')
        for opt in ('0_1_1', 'fixed', 'symmetric'):
            net = small_model(paired_opt=opt).zuker.net.cuda()
            with self.subTest(opt=opt), torch.autocast('cuda', dtype=torch.float16):
                expected = dense_reference(net, encoded)
                with patch('mxfold2.fold.layers._PAIR_TILE_CELLS', 4096):
                    actual = net._pair_scores(encoded)
                torch.testing.assert_close(actual, expected, rtol=.005, atol=.005)

    def test_training_randomness_and_eval_gradients_are_preserved(self):
        net = small_model(paired_opt='0_1_1', dropout_rate=.2, fc_dropout_rate=.3,
                          stochastic_depth_2d='0.75').zuker.net
        encoded = torch.randn(2, 13, 8, requires_grad=True)
        inputs = (encoded, *net.fc_paired.parameters())
        for training, grad in ((True, False), (True, True), (False, True)):
            with self.subTest(training=training, grad=grad), torch.set_grad_enabled(grad):
                net.train(training)
                torch.manual_seed(17)
                expected = dense_reference(net, encoded)
                state = torch.get_rng_state()
                torch.manual_seed(17)
                actual = net._pair_scores(encoded)
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if grad:
                    ref_grad = torch.autograd.grad(expected.square().sum(), inputs)
                    gradients = torch.autograd.grad(actual.square().sum(), inputs)
                    torch.testing.assert_close(gradients, ref_grad, rtol=0, atol=0)

    def test_checkpoint_preserves_dropout_gradients_and_rng(self):
        for opt in ('0_1_1', 'symmetric', 'fixed'):
            for dtype in ('float32', 'float16'):
                with self.subTest(opt=opt, dtype=dtype):
                    net = small_model(paired_opt=opt, dropout_rate=.2, fc_dropout_rate=.3,
                                      cpu_matrix_dtype=dtype, stochastic_depth_2d='0.75',
                                      resnet_every_n=2).zuker.net.train()
                    other = copy.deepcopy(net)
                    other.fc_paired.checkpoint_pair_cnn = True
                    encoded = torch.randn(2, 17, 8, requires_grad=True)
                    def step(model):
                        torch.manual_seed(42)
                        out = model._pair_scores(encoded)
                        grads = torch.autograd.grad(out.square().sum(),
                                                    (encoded, *model.fc_paired.parameters()))
                        return out, grads, torch.get_rng_state()
                    expected = step(net)
                    with patch('torch.utils.checkpoint.checkpoint', wraps=checkpoint) as recompute:
                        actual = step(other)
                    self.assertEqual(recompute.call_count, len(net.fc_paired.conv))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_config_roundtrip(self):
        parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        sub = parser.add_subparsers()
        Train.add_args(sub)
        Predict.add_args(sub)
        args = parser.parse_args(['train', 'example.lst', '--checkpoint-pair-cnn'])
        model, config = Common().build_model(args)
        self.assertTrue(model.zuker.net.fc_paired.checkpoint_pair_cnn)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'checkpoint.conf')
            Train().save_config(path, config)
            loaded = parser.parse_args(['predict', '@' + path, 'example.fa'])
            self.assertTrue(loaded.checkpoint_pair_cnn)
            self.assertFalse(parser.parse_args(['train', 'example.lst']).checkpoint_pair_cnn)


if __name__ == '__main__':
    unittest.main()
