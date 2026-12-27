"""Dense-trained release weights work unchanged with the banded pipeline."""
import argparse
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import torch

from mxfold2 import interface
from mxfold2.common import Common
from mxfold2.fold.attention import local_self_attention
from mxfold2.predict import Predict
from test_banded_cpu import RejectSquareTensor


def pretrained_model(fold='LinFold', distance=None, beam=100):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
    Predict.add_args(parser.add_subparsers())
    command = ['predict', '@' + str(root / 'mxfold2/models/TrainSetAB.conf'),
               '--fold', fold, '--beam-size', str(beam), 'unused.fa']
    if distance is not None:
        command += ['--max-pair-distance', str(distance)]
    args = parser.parse_args(command)
    model, _ = Common().build_model(args)
    state = torch.load(root / 'mxfold2/models/TrainSetAB.pth',
                       map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    required_missing = [key for key in missing if '.shape_head_' not in key]
    if required_missing or unexpected:
        raise AssertionError((required_missing, unexpected))
    return model.eval(), state


class PretrainedBandedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        interface.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        interface.set_num_threads(cls.threads)

    def test_release_weights_scores_structures_and_counts_match_below_distance(self):
        rng = random.Random(20261104)
        sequences = ['GGGAAACCC',
                     'GGAUGGAUGUCUGAGCGGUUGAAAGAGUCGGUCUUGAAAACCGAAGUAUUGAUAGGAAUACCGGGGGUUCGAAUCCCUCUCCAUCCG',
                     ''.join(rng.choice('ACGU') for _ in range(127)),
                     ''.join(rng.choice('ACGU') for _ in range(128))]
        for fold in ('Zuker', 'LinFold'):
            model, state = pretrained_model(fold)
            with torch.no_grad():
                for sequence in sequences:
                    with self.subTest(fold=fold, length=len(sequence)):
                        model.zuker.net.max_pair_distance = None
                        dense = model([sequence], return_count=True)
                        model.zuker.net.max_pair_distance = 128
                        banded = model([sequence], return_count=True)
                        torch.testing.assert_close(dense[0], banded[0], rtol=0, atol=0)
                        self.assertEqual(dense[1:3], banded[1:3])
                        for branch in ('turner', 'positional'):
                            for name, tensor in dense[3][0][branch].items():
                                if name.startswith(('score_', 'count_')):
                                    torch.testing.assert_close(tensor, banded[3][0][branch][name],
                                                               rtol=0, atol=0, msg=name)
                loaded = model.state_dict()
                for name, tensor in state.items():
                    self.assertTrue(torch.equal(loaded[name], tensor), name)

    def test_release_weights_run_long_sequence_with_local_attention_and_packed_counts(self):
        length, distance = 2048, 32
        rng = random.Random(20261104)
        sequence = ''.join(rng.choice('ACGU') for _ in range(length))
        model, state = pretrained_model(distance=distance, beam=32)
        with torch.no_grad(), RejectSquareTensor(length + 1), \
                patch.object(model.zuker.net.encoder.att, 'forward',
                             side_effect=AssertionError('global attention used')), \
                patch('mxfold2.fold.layers.local_self_attention', wraps=local_self_attention) as local:
            output = model([sequence], return_count=True)
        self.assertEqual(local.call_count, 1)
        self.assertEqual(local.call_args.args[2], distance)
        self.assertTrue(torch.isfinite(output[0]).all())
        self.assertEqual(len(output[1][0]), length)
        self.assertEqual(len(output[2][0]), length + 1)
        for i, j in enumerate(output[2][0]):
            if i and j:
                self.assertTrue(0 < j <= length)
                self.assertEqual(output[2][0][j], i)
        positional = output[3][0]['positional']
        for name in ('score_helix_stacking', 'count_helix_stacking',
                     'score_mismatch_internal', 'count_mismatch_internal'):
            self.assertEqual(positional[name].shape, (length + 1, 2 * distance + 1))
        self.assertLessEqual(model.fold_wrapper.storage_stats()['max_beam'], 32)
        for name, tensor in state.items():
            self.assertTrue(torch.equal(model.state_dict()[name], tensor), name)


if __name__ == '__main__':
    unittest.main()
