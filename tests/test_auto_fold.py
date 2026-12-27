"""Sequence-length routing must agree with running each backend separately."""
import argparse
from pathlib import Path
import tempfile
import unittest

import torch

from mxfold2 import interface
from mxfold2.common import Common
from mxfold2.fold.mix import MixedFold
from mxfold2.fold.mix_linfold import MixedLinFold
from mxfold2.predict import Predict
from mxfold2.train import Train
from test_banded_pairs import small_model
from test_pretrained_banded import pretrained_model


class AutoFoldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(interface.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        interface.set_num_threads(1)
        cls.parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
        subs = cls.parser.add_subparsers()
        Train.add_args(subs)
        Predict.add_args(subs)

    def build(self, *extra):
        args = self.parser.parse_args(['train', 'unused', '--fold', 'Auto',
                                       '--max-pair-distance', '12', '--beam-size', '8', *extra])
        return Common().build_model(args)

    def test_config(self):
        for kind in ('Mix', 'Positional'):
            model, config = self.build('--model', kind)
            self.assertEqual(config['full_matrix_max_length'], 8)
            self.assertIn('Zuker', type(model.wrapper_for_length(8)).__name__)
            self.assertIn('LinFold', type(model.wrapper_for_length(9)).__name__)
            with tempfile.TemporaryDirectory() as d:
                path = str(Path(d) / 'auto.conf')
                Train().save_config(path, config)
                args = self.parser.parse_args(['predict', '@'+path, 'unused'])
                self.assertEqual((args.fold, args.beam_size, args.max_pair_distance,
                                  args.full_matrix_max_length), ('Auto', 8, 12, 8))
        with self.assertRaises(ValueError):
            self.build('--beam-size', '0')
        with self.assertRaises(ValueError):
            self.build('--full-matrix-max-length', '-1')
        with self.assertRaises(ValueError):
            self.build('--model', 'Turner')

    @torch.no_grad()
    def test_pretrained_short_and_long_in_one_call(self):
        dense, _ = pretrained_model(fold='Zuker')
        linear, _ = pretrained_model(distance=12, beam=8)
        auto, _ = pretrained_model(distance=12, beam=8)
        auto.zuker.net.full_matrix_max_length = 24
        sequences = ['GC'*12, 'GC'*20, 'GGGAAACCC']
        output = auto(sequences, return_partfunc=True)
        for i, (seq, ref) in enumerate(zip(sequences, [dense, linear, dense])):
            expected = ref([seq], return_partfunc=True)
            for a, b in zip(output, expected):
                self.assertEqual(a[i], b[0])
        self.assertLessEqual(auto.fold_wrapper.storage_stats()['max_beam'], 8)

    def test_mixed_layout_training(self):
        torch.manual_seed(71)
        for dtype in ('float32', 'float16'):
            options = dict(num_att=2, cpu_matrix_dtype=dtype)
            auto = small_model(MixedLinFold, full_matrix_max_length=9,
                               max_pair_distance=4, beam_size=3, **options).train()
            dense = small_model(MixedFold, **options).train()
            linear = small_model(MixedLinFold, max_pair_distance=4, beam_size=3, **options).train()
            for other in (dense, linear):
                other.load_state_dict(auto.state_dict(), strict=True)
            short, long = 'GGGAAACCC', 'GC'*11
            torch.manual_seed(12)
            output = auto([short, long], perturb=.05, return_count=True)
            for params in output[3:]:
                self.assertNotIn('max_pair_distance', params[0]['positional'])
                self.assertEqual(params[1]['positional']['pair_bandwidth'], 4)
            clean = auto([short, long], param=output[4])[0]
            (output[0] + clean).sum().backward()
            torch.manual_seed(12)
            for i, (model, seq) in enumerate(((dense, short), (linear, long))):
                ref = model([seq], perturb=.05, return_count=True)
                self.assertEqual(output[1][i], ref[1][0])
                self.assertEqual(output[0][i], ref[0][0])
                ref_clean = model([seq], param=ref[4])[0]
                self.assertEqual(clean[i], ref_clean[0])
                (ref[0] + ref_clean).sum().backward()
            for p, q, r in zip(auto.parameters(), dense.parameters(), linear.parameters()):
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad + r.grad)
            torch.optim.SGD(auto.parameters(), lr=.001).step()
            self.assertTrue(torch.isfinite(auto([short, long])[0]).all())
