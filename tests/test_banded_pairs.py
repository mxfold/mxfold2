"""Diagonal pair features, compared with dense features and real MAP folds."""
import argparse
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from mxfold2 import param_turner2004
from mxfold2 import interface
from mxfold2.common import Common
from mxfold2.fold.banded import band_indices, band_to_dense
from mxfold2.fold.layers import NeuralNet, PairedLayer, Transform2D
from mxfold2.fold.mix import MixedFold
from mxfold2.fold.mix_linfold import MixedLinFold
from mxfold2.fold.rnafold import RNAFold
from mxfold2.fold.shape_layers import Wu
from mxfold2.loss.shape_nll_loss import ShapeNLLLoss
from mxfold2.loss.shape_rank_loss import ShapeRankLoss
from mxfold2.predict import Predict
from mxfold2.train import Train


def small_model(cls=MixedFold, **options):
    config = dict(
        init_param=param_turner2004, embed_size=4,
        num_filters=(8,), filter_size=(3,), pool_size=(1,),
        num_hidden_units=(4,), num_paired_filters=(8, 8),
        paired_filter_size=(3, 3), paired_opt='symmetric',
        dropout_rate=0., fc_dropout_rate=0., additional_params=True,
        mix_type='add',
    )
    config.update(options)
    return cls(**config).eval()


def dense_band_reference(head, features, distance):
    """Use actual square convolutions and normalize only real band cells."""
    batch, length, _, _ = features.shape
    positions = torch.arange(length)
    mask = (positions[:, None] - positions[None, :]).abs() <= distance
    x = features.permute(0, 3, 1, 2).masked_fill(~mask, 0)
    diag = 1 if head.exclude_diag or head.paired_opt == 'symmetric' else 0
    if head.paired_opt == 'symmetric':
        x = torch.triu(x, diagonal=diag)
    else:
        x = torch.cat((torch.triu(x, diagonal=diag), torch.tril(x, diagonal=-1)))
    for i, block in enumerate(head.conv):
        if i % head.resnet_every_n == 0:
            skip = x
        y = block[0](x)
        real = y[:, :, mask]
        mean = real.mean((1, 2))[:, None, None, None]
        var = real.var((1, 2), unbiased=False)[:, None, None, None]
        y = (y - mean) / (var + block[1].eps).sqrt()
        y = (y * block[1].weight[None, :, None, None]
             + block[1].bias[None, :, None, None])
        y = block[3](block[2](y)).masked_fill(~mask, 0)
        x = skip + y if (head.resnet and (i + 1) % head.resnet_every_n == 0
                         and skip.shape[1] == y.shape[1]) else y
    if head.paired_opt == 'symmetric':
        x = torch.triu(x, diagonal=1)
        x = x + x.transpose(2, 3)
    else:
        upper, lower = x.split(batch)
        x = torch.triu(upper, diagonal=diag)
        if head.paired_opt == 'fixed':
            x = x + torch.tril(lower, diagonal=-1)
    return head.fc(x.permute(0, 2, 3, 1)).masked_fill(~mask[:, :, None], 0)


class BandedPairsTest(unittest.TestCase):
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
        torch.manual_seed(21)

    def test_short_sequences_match_scores_structures_counts_and_gradients(self):
        sequences = ['GGGAAACCC', 'GCGAAACGC']
        for cls in (MixedFold, MixedLinFold):
            for opt in ('symmetric', 'fixed', '0_1_1'):
                with self.subTest(fold=cls.__name__, paired_opt=opt):
                    dense = small_model(cls, paired_opt=opt)
                    banded = copy.deepcopy(dense)
                    banded.zuker.net.max_pair_distance = 32
                    a = dense(sequences, return_count=True)
                    b = banded(sequences, return_count=True)
                    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
                    self.assertEqual(a[1:3], b[1:3])
                    for pa, pb in zip(a[3], b[3]):
                        for name in pa['positional']:
                            torch.testing.assert_close(pa['positional'][name],
                                                       pb['positional'][name], rtol=0, atol=0)
                    a[0].sum().backward()
                    b[0].sum().backward()
                    for (_, p), (_, q) in zip(dense.named_parameters(), banded.named_parameters()):
                        if p.grad is not None:
                            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_all_pair_joins_match_when_distance_covers_sequence(self):
        for join in ('cat', 'add', 'mul', 'bilinear'):
            with self.subTest(join=join):
                model = small_model(pair_join=join)
                expected = model.zuker.net(['GGGAAACCC'])[0]
                # Include the boundary: the dummy base is index 0, last base 9.
                model.zuker.net.max_pair_distance = 9
                actual = model.zuker.net(['GGGAAACCC'])[0]
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_band_transform_matches_dense_pairs_at_edges(self):
        length, distance = 17, 3
        left, right = torch.randn(2, length, 4), torch.randn(2, length, 4)
        positions = torch.arange(length)
        outside = (positions[:, None] - positions[None, :]).abs() > distance
        for join in ('cat', 'add', 'mul'):
            with self.subTest(join=join):
                transform = Transform2D(join)
                expected = transform(left, right).masked_fill(outside[None, :, :, None], 0)
                actual = band_to_dense(transform(left, right, distance), distance)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bundled_pretrained_model_matches_for_short_sequences(self):
        root = Path(__file__).resolve().parents[1]
        parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        Predict.add_args(parser.add_subparsers())
        args = parser.parse_args(['predict', '@' + str(root / 'mxfold2/models/TrainSetAB.conf'),
                                  'unused.fa'])
        model, _ = Common().build_model(args)
        state = torch.load(root / 'mxfold2/models/TrainSetAB.pth', map_location='cpu',
                           weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all('.shape_head_' in key for key in missing))
        model.eval()
        sequences = ['GGGAAACCC',
                     'GGAUGGAUGUCUGAGCGGUUGAAAGAGUCGGUCUUGAAAACCGAAGUAUUGAUAGGAAUACCGGGGGUUCGAAUCCCUCUCCAUCCG']
        with torch.no_grad():
            for sequence in sequences:
                model.zuker.net.max_pair_distance = None
                expected = model([sequence])
                model.zuker.net.max_pair_distance = 128
                actual = model([sequence])
                torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                self.assertEqual(actual[1:], expected[1:])

    def test_zero_distance_retains_only_diagonal_scores(self):
        sequence = 'GGGAAACCC'
        for join in ('cat', 'add', 'mul', 'bilinear'):
            with self.subTest(join=join):
                scores, _ = small_model(pair_join=join, max_pair_distance=0).zuker.net([sequence])
                scores = band_to_dense(scores, 0)
                outside = ~torch.eye(len(sequence) + 1, dtype=torch.bool)
                self.assertEqual(scores[:, outside].count_nonzero(), 0)
                self.assertTrue(torch.isfinite(scores).all())

    def test_banded_convolutions_and_gradients_match_dense_reference(self):
        length, distance = 11, 2
        rows, columns, valid = band_indices(length, distance, 'cpu')
        for opt in ('symmetric', 'fixed', '0_1_1'):
            for every in (1, 2):
                with self.subTest(paired_opt=opt, resnet_every_n=every):
                    head = PairedLayer(6, 3, filters=(6, 6), ksize=(3, 5),
                                       fc_layers=(4,), exclude_diag=False,
                                       paired_opt=opt, resnet_every_n=every).double().eval()
                    reference = copy.deepcopy(head)
                    features = torch.randn(2, length, length, 6, dtype=torch.float64,
                                           requires_grad=True)
                    compressed = features[:, rows, columns.clamp(0, length - 1), :]
                    compressed = compressed.masked_fill(~valid[None, :, :, None], 0)
                    actual = band_to_dense(head.forward_banded(compressed, distance), distance)
                    expected = dense_band_reference(reference, features, distance)
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    for p, q in zip(head.parameters(), reference.parameters()):
                        torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-9)

    def test_all_joins_mask_distant_scores_and_feature_extraction(self):
        sequence = 'GGGAAACCC' * 3
        distance = 3
        positions = torch.arange(len(sequence) + 1)
        distant = (positions[:, None] - positions[None, :]).abs() > distance
        for join in ('cat', 'add', 'mul', 'bilinear'):
            with self.subTest(join=join):
                net = small_model(pair_join=join, max_pair_distance=distance).zuker.net
                scores, _ = net([sequence])
                self.assertEqual(scores.device.type, 'cpu')
                self.assertEqual(scores.shape[2], 2 * distance + 1)
                scores = band_to_dense(scores, distance)
                self.assertEqual(scores[:, distant, :].count_nonzero(), 0)
                self.assertGreater(scores[:, ~distant, :].abs().sum(), 0)
                _, _, aggregate = net.extract_features([sequence])
                torch.testing.assert_close(aggregate, scores.mean(dim=2))

    def test_long_pairs_remain_available_to_turner(self):
        sequence = 'GGG' + 'A' * 18 + 'CCC'
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__), torch.no_grad():
                model = small_model(cls, max_pair_distance=3)
                for p in model.zuker.parameters():
                    p.zero_()
                result = model([sequence])
                turner = RNAFold(init_param=param_turner2004)
                expected = turner([sequence])
                self.assertEqual(result[1:3], expected[1:3])
                torch.testing.assert_close(result[0], expected[0])
                self.assertTrue(any(j - i > 3 for i, j in enumerate(result[2][0]) if j > i))
                initial = result[0].clone()
                model.turner.score_stack.add_(1.)
                changed = model([sequence], constraint=result[2])[0]
                self.assertGreater(float(changed - initial), 0.)

    def test_perturbation_stays_in_band_and_does_not_modify_clean_parameters(self):
        sequence = 'GCGAAACGC' * 2
        positions = torch.arange(len(sequence) + 1)
        distant = (positions[:, None] - positions[None, :]).abs() > 8
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__):
                model = small_model(cls, max_pair_distance=8)
                clean = model.make_param([sequence])[0]['positional']
                noisy, original = model.make_param([sequence], perturb=.1)
                for name in ('score_helix_stacking', 'score_mismatch_internal', 'score_base_hairpin'):
                    torch.testing.assert_close(clean[name], original[0]['positional'][name], rtol=0, atol=0)
                    scores = band_to_dense(noisy[0]['positional'][name][None, :, :, None], 8)[0, :, :, 0]
                    self.assertEqual(scores[distant].count_nonzero(), 0)
                partners = [0, 9, 8, 7, 0, 0, 0, 3, 2, 1,
                            18, 17, 16, 0, 0, 0, 12, 11, 10]
                result = model([sequence], return_count=True, perturb=.1,
                               constraint=[partners])
                result[0].sum().backward()
                grad = model.zuker.net.fc_paired.conv[0][0].weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum(), 0.)

    def test_band_storage_scales_with_length_times_distance(self):
        distance = 4
        for length in (128, 256):
            inputs = torch.randn(1, length, 16)
            features = Transform2D()(inputs, inputs, distance)
            self.assertEqual(features.shape, (1, length, 2 * distance + 1, 32))
            self.assertLess(features.numel(), length * length * 32 // 10)

    def test_imle_losses_backpropagate_through_banded_parameters(self):
        sequence = 'GCGAAACGC' * 2
        targets = [torch.tensor([-999.] + [.8] * 3 + [.05] * 3 + [.8] * 3
                                + [.05] * 3 + [.8] * 3 + [.05] * 3)]
        for kind in ('rank', 'nll'):
            with self.subTest(loss=kind):
                torch.manual_seed(21)
                model = small_model(max_pair_distance=8)
                options = dict(perturb=.1, nu=10., normalization='rms', difference_mode='central')
                if kind == 'rank':
                    loss_fn = ShapeRankLoss(model, objective='mann_whitney', **options)
                else:
                    loss_fn = ShapeNLLLoss(model, [Wu()], **options)
                loss = loss_fn([sequence], targets).sum()
                loss.backward()
                grad = model.zuker.net.fc_paired.conv[0][0].weight.grad
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm(), 0.)

    def test_cli_accepts_and_propagates_distance(self):
        parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        Predict.add_args(parser.add_subparsers())
        for fold in ('Zuker', 'LinFold'):
            args = parser.parse_args(['predict', 'unused.fa', '--fold', fold,
                                      '--max-pair-distance', '64'])
            model, config = Common().build_model(args)
            self.assertEqual(config['max_pair_distance'], 64)
            self.assertEqual(model.zuker.net.max_pair_distance, 64)
        self.assertIsNone(parser.parse_args(['predict', 'unused.fa']).max_pair_distance)
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                parser.parse_args(['predict', 'unused.fa', '--max-pair-distance', '-1'])
        with self.assertRaises(ValueError):
            NeuralNet(max_pair_distance=-1)
        train_parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        Train.add_args(train_parser.add_subparsers())
        args = train_parser.parse_args(['train', 'unused.lst', '--max-pair-distance', '64'])
        _, config = Common().build_model(args)
        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / 'model.conf')
            Train().save_config(filename, config)
            restored = parser.parse_args(['predict', '@' + filename, 'unused.fa'])
            self.assertEqual(restored.max_pair_distance, 64)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA GPU required')
    def test_gpu_memory_and_backward(self):
        try:
            torch.empty(1, device='cuda')
        except RuntimeError as error:
            if 'out of memory' in str(error).lower():
                self.skipTest('CUDA runtime cannot initialize: no free GPU memory')
            raise
        model = small_model(max_pair_distance=16, num_att=2).cuda()
        sequence = 'GCGAAACGC' * 2
        partners = [0, 9, 8, 7, 0, 0, 0, 3, 2, 1,
                    18, 17, 16, 0, 0, 0, 12, 11, 10]
        result = model([sequence], return_count=True, perturb=.1, constraint=[partners])
        self.assertEqual(result[0].device.type, 'cuda')
        self.assertEqual(result[3][0]['positional']['count_helix_stacking'].device.type, 'cpu')
        result[0].sum().backward()
        self.assertGreater(model.zuker.net.fc_paired.conv[0][0].weight.grad.abs().sum(), 0.)
        net = model.zuker.net.eval()
        sequence = 'GCGAAACGC' * 28
        with torch.no_grad():
            peaks = []
            for distance in (None, 16):
                net.max_pair_distance = distance
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                scores, _ = net([sequence])
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - before)
                del scores
            self.assertLess(peaks[1], peaks[0] // 2)


if __name__ == '__main__':
    unittest.main()
