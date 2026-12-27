"""LinFold probabilities must only use states kept by the inside pass."""
import math
import unittest

import torch

from mxfold2 import interface, param_turner2004
from mxfold2.fold.linfoldv import LinFoldV
from mxfold2.fold.mix_linfold import MixedLinFold
from test_banded_cpu import RejectSquareTensor
from test_banded_pairs import small_model


class LinFoldBPPTest(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        interface.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        self.addCleanup(interface.set_num_threads, self.threads)

    @torch.no_grad()
    def test_pruned_states_stay_pruned_after_probabilities(self):
        beam = 2
        turner = LinFoldV(param_turner2004, beam_size=beam)
        mixed = small_model(MixedLinFold, beam_size=beam, max_pair_distance=8,
                            cpu_matrix_dtype='float16')
        for p in mixed.zuker.parameters():
            p.zero_()
        for length in (64, 128, 256):
            seq = 'GC' * (length // 2)
            with self.subTest(length=length), RejectSquareTensor(length + 1):
                expected = turner([seq], return_partfunc=True)
                actual = mixed([seq], return_partfunc=True)
                self.assertEqual(actual[3:], expected[3:])
                for model in (turner, mixed):
                    stats = model.fold_wrapper.storage_stats()
                    self.assertLessEqual(stats['max_beam'], beam)
                    self.assertLessEqual(stats['states'], (length+1) * (7*beam+1))
                rows = actual[4][0]
                self.assertEqual(len(rows), length+1)
                self.assertTrue(any(j-i > 8 for i, row in enumerate(rows) for j, _ in row))
                for i, row in enumerate(rows):
                    indices = [j for j, _ in row]
                    self.assertEqual(indices, sorted(set(indices)))
                    self.assertTrue(all(i < j <= length and 0 < p <= 1 for j, p in row))

    @torch.no_grad()
    def test_uniform_partition_and_cutoff_after_accumulation(self):
        # Choosing k bases on each side of the loop fixes the noncrossing
        # matching. Sum binom(3,k)^2 = 20 structures at equal weight.
        seq = 'GGGAAACCC'
        model = LinFoldV(param_turner2004, beam_size=100)
        for p in model.parameters():
            p.zero_()
        counts = [[1, 3, 6], [3, 4, 3], [6, 3, 1]]
        self.addCleanup(interface.set_bpp_cutoff, 0.01)
        for cutoff in (0., .19):
            interface.set_bpp_cutoff(cutoff)
            for helix in (0, 1, 2, 30):
                with self.subTest(helix=helix, cutoff=cutoff):
                    result = model([seq], return_partfunc=True, max_helix_length=helix)
                    self.assertAlmostEqual(result[3][0], math.log(20), places=5)
                    pairs = {(i, j): p for i, row in enumerate(result[4][0]) for j, p in row}
                    expected = {(i, j): c/20 for i, row in enumerate(counts, 1)
                                for j, c in enumerate(row, 7) if c/20 >= cutoff}
                    self.assertEqual(pairs.keys(), expected.keys())
                    for pair, p in pairs.items():
                        self.assertAlmostEqual(p, expected[pair], places=6)

    @torch.no_grad()
    def test_required_pair_in_initial_prefix(self):
        model = LinFoldV(param_turner2004, beam_size=100)
        for p in model.parameters():
            p.zero_()
        for prefix in ('', 'A', 'AA'):
            seq = prefix + 'GAAAC'
            i = len(prefix) + 1
            constraint = [-1] * (len(seq)+1)
            constraint[i] = -4
            with self.subTest(seq=seq):
                result = model([seq], return_partfunc=True, constraint=[constraint])
                self.assertEqual(result[1][0], '.' * len(prefix) + '(...)')
                self.assertEqual(result[3][0], 0.)
                self.assertEqual(result[4][0][i], [(len(seq), 1.)])

    @torch.no_grad()
    def test_unreachable_partition_has_no_probability_mass(self):
        seq = 'GAAACA'
        model = LinFoldV(param_turner2004, beam_size=2)
        # The final A has to pair, but it has no possible partner.
        param = model.make_param_on_cpu(model.make_param([seq])[0])
        log_z, bpp = model.fold_wrapper.compute_basepairing_probabilities(
            seq, param, constraint=[-1] * len(seq) + [-4])
        self.assertEqual(log_z, torch.finfo(torch.float32).min)
        self.assertEqual(bpp, [[] for _ in range(len(seq)+1)])

    @torch.no_grad()
    def test_options_are_shared_with_viterbi_and_local_to_each_sequence(self):
        seq = 'GGGAAACCC'
        model = LinFoldV(param_turner2004, beam_size=4)
        constraint = [-1] * (len(seq)+1)
        reference = [0] * (len(seq)+1)
        batch = model([seq, seq], return_partfunc=True, constraint=[constraint, None],
                      reference=[reference, None], pseudoenergy=[torch.full((len(seq),), 10.), None])
        plain = model([seq], return_partfunc=True)
        self.assertNotEqual(batch[3][0], batch[3][1])
        for values, expected in zip(batch, plain):
            self.assertEqual(values[1], expected[0])

    @torch.no_grad()
    def test_low_level_mixed_1d_wrapper_exports_probabilities(self):
        seq = 'GC' * 32
        model = small_model(MixedLinFold)
        param = model.make_param_on_cpu(model.make_param([seq])[0])
        for name, value in param['positional'].items():
            if name.startswith('score_'):
                value.zero_()
        param['positional'].update(score_paired=torch.zeros(len(seq)+1),
                                   count_paired=torch.zeros(len(seq)+1))
        wrapper = interface.MixedLinFoldPositional1DWrapper(2)
        actual = wrapper.compute_basepairing_probabilities(seq, param)
        expected = interface.LinFoldTurnerWrapper(2).compute_basepairing_probabilities(
            seq, param['turner'])
        self.assertEqual(actual, expected)
        self.assertLessEqual(wrapper.storage_stats()['max_beam'], 2)


if __name__ == '__main__':
    unittest.main()
