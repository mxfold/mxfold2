"""Distance-limited mixed scores fall back to unweighted Turner motifs."""
import unittest

import torch

from mxfold2 import interface
from mxfold2.fold.mix import MixedFold
from mxfold2.fold.mix_linfold import MixedLinFold
from test_banded_pairs import small_model


def constrained_sequence(length, pairs):
    bases = ['A'] * length
    partners = [0] * (length + 1)
    for i, j in pairs:
        bases[i - 1], bases[j - 1] = 'G', 'C'
        partners[i], partners[j] = j, i
    return ''.join(bases), [partners]


def nonzero_neural_model(cls, distance, **options):
    model = small_model(cls, max_pair_distance=distance, **options)
    # Make the discarded global length/scalar terms observably nonzero.
    with torch.no_grad():
        for parameter in model.zuker.parameters():
            parameter.fill_(.1)
    return model


class TurnerFallbackTest(unittest.TestCase):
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

    def test_hairpin_boundary_preserves_near_mix_and_uses_pure_turner_outside(self):
        distance = 8
        for cls in (MixedFold, MixedLinFold):
            for weights in ((.5, .5), (1., 1.), (.25, 1.75), (0., 1.)):
                for span in (distance - 1, distance, distance + 1, distance + 2):
                    with self.subTest(fold=cls.__name__, weights=weights, span=span), torch.no_grad():
                        model = nonzero_neural_model(
                            cls, distance, score_weight_turner=weights[0],
                            score_weight_positional=weights[1],
                            count_weight_turner=.4, count_weight_positional=.6)
                        seq, pairs = constrained_sequence(span + 1, [(1, span + 1)])
                        param = model.make_param([seq])
                        actual = model([seq], param=param, constraint=pairs, return_count=True)
                        turner = model.turner([seq], param=[dict(param[0]['turner'])],
                                             constraint=pairs, return_count=True)
                        if span > distance:
                            torch.testing.assert_close(actual[0], turner[0], rtol=0, atol=0)
                            for name, tensor in actual[3][0]['positional'].items():
                                if name.startswith('count_'):
                                    self.assertEqual(tensor.count_nonzero(), 0, name)
                            # Counts use weight 1 even if count_weight_turner != 1.
                            for name, tensor in turner[3][0].items():
                                if name.startswith('count_'):
                                    torch.testing.assert_close(actual[3][0]['turner'][name],
                                                               tensor, rtol=0, atol=0)
                        else:
                            positional = model.zuker([seq], param=[param[0]['positional']],
                                                     constraint=pairs)
                            expected = weights[0] * turner[0] + weights[1] * positional[0]
                            torch.testing.assert_close(actual[0], expected)
                            self.assertGreater(actual[3][0]['positional']['count_hairpin_length'].sum(), 0.)
                        self.assertEqual(actual[2], pairs)

    def test_outside_noisy_motifs_have_zero_neural_gradient(self):
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__):
                model = nonzero_neural_model(cls, 8, mix_type='average')
                seq, pairs = constrained_sequence(10, [(1, 10)])
                output = model([seq], constraint=pairs, return_count=True, perturb=.3)
                output[0].sum().backward()
                self.assertTrue(all(p.grad is None or p.grad.count_nonzero() == 0
                                    for p in model.zuker.parameters()))
                self.assertTrue(all(tensor.count_nonzero() == 0
                                    for name, tensor in output[3][0]['positional'].items()
                                    if name.startswith('count_')))

    def test_outer_internal_loop_drops_nearby_inner_mismatch_and_length_terms(self):
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__), torch.no_grad():
                model = nonzero_neural_model(cls, 10, mix_type='average')
                seq, pairs = constrained_sequence(24, [(1, 24), (4, 12)])
                param = model.make_param([seq])
                output = model([seq], param=param, constraint=pairs, return_count=True)
                positional = output[3][0]['positional']
                names = ('internal_length', 'internal_explicit', 'internal_symmetry',
                         'internal_asymmetry', 'mismatch_internal', 'base_internal')
                for name in names:
                    self.assertEqual(positional['count_' + name].count_nonzero(), 0, name)
                    positional['score_' + name] = positional['score_' + name] + 1000.
                changed = model([seq], param=param, constraint=pairs)
                torch.testing.assert_close(output[0], changed[0], rtol=0, atol=0)
                # The small hairpin inside the distant loop still uses the NN.
                self.assertGreater(positional['count_hairpin_length'].sum(), 0.)

    def test_distant_bulge_matches_turner(self):
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__), torch.no_grad():
                model = nonzero_neural_model(cls, 8, mix_type='average')
                seq, pairs = constrained_sequence(24, [(1, 24), (2, 20)])
                output = model([seq], constraint=pairs, return_count=True)
                expected = model.turner([seq], constraint=pairs)
                torch.testing.assert_close(output[0], expected[0], rtol=0, atol=0)
                self.assertEqual(output[3][0]['positional']['count_bulge_length'].count_nonzero(), 0)

    def test_grouped_helix_uses_its_outer_pair_at_the_boundary(self):
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__), torch.no_grad():
                model = nonzero_neural_model(cls, 6, mix_type='average')
                seq, pairs = constrained_sequence(9, [(1, 9), (2, 8), (3, 7)])
                param = model.make_param([seq])
                output = model([seq], param=param, constraint=pairs, return_count=True)
                positional = output[3][0]['positional']
                for name in ('helix_stacking', 'helix_length'):
                    self.assertEqual(positional['count_' + name].count_nonzero(), 0)
                    positional['score_' + name] = positional['score_' + name] + 1000.
                changed = model([seq], param=param, constraint=pairs)
                torch.testing.assert_close(changed[0], output[0], rtol=0, atol=0)
                self.assertGreater(positional['count_hairpin_length'].sum(), 0.)

    def test_multi_loop_closing_scalars_fall_back_but_near_branches_stay_mixed(self):
        for cls in (MixedFold, MixedLinFold):
            with self.subTest(fold=cls.__name__), torch.no_grad():
                model = nonzero_neural_model(cls, 10, mix_type='average')
                seq, pairs = constrained_sequence(30, [(1, 30), (3, 11), (15, 23)])
                param = model.make_param([seq])
                output = model([seq], param=param, constraint=pairs, return_count=True)
                positional = output[3][0]['positional']
                self.assertEqual(positional['count_multi_base'].count_nonzero(), 0)
                self.assertEqual(float(positional['count_multi_paired'].sum()), 1.)
                positional['score_multi_base'] = positional['score_multi_base'] + 1000.
                changed = model([seq], param=param, constraint=pairs)
                torch.testing.assert_close(changed[0], output[0], rtol=0, atol=0)
                self.assertEqual(float(output[3][0]['turner']['count_ml_closing'].sum()), 1.)


if __name__ == '__main__':
    unittest.main()
