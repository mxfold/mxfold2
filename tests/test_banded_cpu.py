"""CPU scores/counts stay packed all the way through the native folding oracle."""
import copy
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from mxfold2 import interface
from mxfold2.fold.banded import band_indices, band_to_dense, banded_interval_sum
from mxfold2.fold.mix import MixedFold
from mxfold2.fold.mix_linfold import MixedLinFold
from test_banded_pairs import small_model


PAIR_NAMES = (
    'basepair', 'helix_stacking', 'mismatch_external', 'mismatch_hairpin',
    'mismatch_internal', 'mismatch_multi', 'base_hairpin', 'base_internal',
    'base_multi', 'base_external',
)


def expanded_parameters(parameters):
    """Legacy dense CPU parameters, for small numerical comparisons only."""
    expanded = []
    for item in parameters:
        positional = item['positional']
        distance = positional['pair_bandwidth']
        dense = {}
        for name, tensor in positional.items():
            if name == 'pair_bandwidth':
                continue
            if name in {'score_' + key for key in PAIR_NAMES}:
                dense[name] = band_to_dense(tensor[None, :, :, None], distance)[0, :, :, 0]
            else:
                dense[name] = tensor
        expanded.append({'turner': item['turner'], 'positional': dense})
    return expanded


class RejectSquareTensor(TorchDispatchMode):
    def __init__(self, length):
        super().__init__()
        self.length = length

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in tree_flatten(result)[0]:
            if isinstance(tensor, torch.Tensor):
                if any(a == b == self.length for a, b in zip(tensor.shape, tensor.shape[1:])):
                    raise AssertionError(f'{func} allocated a square sequence tensor: {tensor.shape}')
        return result


class BandedCPUTest(unittest.TestCase):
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

    def test_native_scores_counts_and_gradients_match_dense_cpu(self):
        sequence = 'GCGAAACGC' * 2
        partners = [[0, 9, 8, 7, 0, 0, 0, 3, 2, 1,
                     18, 17, 16, 0, 0, 0, 12, 11, 10]]
        for cls in (MixedFold, MixedLinFold):
            for distance in (0, 3, 8, 9):
                with self.subTest(fold=cls.__name__, distance=distance):
                    packed = small_model(cls, max_pair_distance=distance)
                    reference = copy.deepcopy(packed)
                    compressed = packed.make_param([sequence])
                    dense = expanded_parameters(reference.make_param([sequence]))
                    actual = packed([sequence], param=compressed, return_count=True, constraint=partners)
                    expected = reference([sequence], param=dense, return_count=True, constraint=partners)
                    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                    self.assertEqual(actual[1:3], expected[1:3])
                    rows, columns, valid = band_indices(len(sequence) + 1, distance, 'cpu')
                    for name in PAIR_NAMES:
                        counts = expected[3][0]['positional']['count_' + name]
                        selected = counts[rows, columns.clamp(0, len(sequence))].masked_fill(~valid, 0)
                        torch.testing.assert_close(actual[3][0]['positional']['count_' + name],
                                                   selected, rtol=0, atol=0)
                    actual[0].sum().backward()
                    expected[0].sum().backward()
                    for (name, p), (_, q) in zip(packed.named_parameters(), reference.named_parameters()):
                        if p.grad is not None:
                            torch.testing.assert_close(p.grad, q.grad, msg=name, rtol=0, atol=0)

    def test_long_turner_pairs_do_not_allocate_distant_count_entries(self):
        model = small_model(MixedLinFold, max_pair_distance=2)
        sequence = 'GGG' + 'A' * 18 + 'CCC'
        partners = [0] * (len(sequence) + 1)
        for i in (1, 2, 3):
            partners[i] = len(sequence) + 1 - i
            partners[partners[i]] = i
        output = model([sequence], constraint=[partners], return_count=True)
        positional = output[3][0]['positional']
        self.assertEqual(output[2], [partners])
        self.assertEqual(positional['count_helix_stacking'].shape, (len(sequence) + 1, 5))
        self.assertEqual(positional['count_helix_stacking'].count_nonzero(), 0)
        self.assertEqual(positional['count_helix_length'].count_nonzero(), 0)
        output[0].sum().backward()

    def test_cpu_storage_is_linear_including_perturbation_and_backward(self):
        distance, beam = 4, 8
        sizes, states, buckets = [], [], []
        for length in (255, 511):
            sequence = ('GCGAAACGC' * (length // 9 + 1))[:length]
            model = small_model(MixedLinFold, max_pair_distance=distance, beam_size=beam)
            # Tied scores must still respect the beam bound.
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            with RejectSquareTensor(length + 1):
                output = model([sequence], return_count=True, perturb=.1)
                output[0].sum().backward()
            positional = output[3][0]['positional']
            elements = 0
            for prefix in ('score_', 'count_'):
                for name in PAIR_NAMES:
                    tensor = positional[prefix + name]
                    self.assertEqual(tensor.shape, (length + 1, 2 * distance + 1))
                    elements += tensor.numel()
            sizes.append(elements)
            stats = model.fold_wrapper.storage_stats()
            states.append(stats['states'])
            buckets.append(stats['buckets'])
            self.assertLessEqual(stats['max_beam'], beam)
        self.assertEqual(sizes[1], 2 * sizes[0])
        self.assertLess(states[1], 2.25 * states[0])
        self.assertLess(buckets[1], 2.25 * buckets[0])

    def test_tied_map_states_obey_the_beam_bound(self):
        beam = 4
        model = small_model(MixedLinFold, max_pair_distance=2, beam_size=beam)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model(['GCGAAACGC' * 20])
        stats = model.fold_wrapper.storage_stats()
        self.assertEqual(stats['max_beam'], beam)
        self.assertLessEqual(stats['states'], (180 + 1) * (7 * beam + 1))
        self.assertLessEqual(stats['buckets'], (180 + 1) * 7 * (2 * beam + 3))

    def test_many_candidates_queued_for_one_partner_keep_only_top_beam(self):
        # All early Gs queue a hairpin for the same first C: incoming
        # candidates can greatly exceed b even with a fixed-width beam.
        beam = 4
        model = small_model(MixedLinFold, max_pair_distance=2, beam_size=beam)
        sequence = 'G' * 96 + 'A' * 8 + 'C' * 96
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            output = model([sequence], return_count=True)
        self.assertEqual(output[1], ['.' * len(sequence)])
        self.assertEqual(model.fold_wrapper.storage_stats()['max_beam'], beam)

    def test_partition_function_uses_packed_scores_and_configured_beam(self):
        sequence = 'GCGAAACGC' * 2
        model = small_model(MixedLinFold, max_pair_distance=3, beam_size=4,
                            max_helix_length=2)
        reference = copy.deepcopy(model)
        with torch.no_grad():
            actual = model([sequence], return_partfunc=True)
            parameters = expanded_parameters(reference.make_param([sequence]))
            expected = reference([sequence], param=parameters, return_partfunc=True)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        self.assertEqual(actual[1:], expected[1:])
        # Neither inside/outside nor probability output uses an N x N table.
        self.assertLess(model.fold_wrapper.storage_stats()['states'], 1000)

    def test_invalid_packed_layout_is_rejected(self):
        model = small_model(MixedLinFold, max_pair_distance=3)
        parameters = model.make_param(['GCGAAACGC' * 2])
        parameters[0]['positional']['pair_bandwidth'] = 4
        with self.assertRaisesRegex(ValueError, 'packed pair-matrix width'):
            model(['GCGAAACGC' * 2], param=parameters)
        with self.assertRaisesRegex(ValueError, 'positive beam_size'):
            small_model(MixedLinFold, max_pair_distance=3, beam_size=0)

    def test_interval_prefix_sums_match_dense_intervals(self):
        values = torch.randn(2, 17)
        dense = torch.stack([torch.triu(torch.ones(17, 17)) * row for row in values])
        dense = dense @ torch.triu(torch.ones(17, 17))
        rows, columns, valid = band_indices(17, 3, 'cpu')
        expected = dense[:, rows, columns.clamp(0, 16)].masked_fill(~valid, 0)
        torch.testing.assert_close(banded_interval_sum(values, 3), expected)


if __name__ == '__main__':
    unittest.main()
