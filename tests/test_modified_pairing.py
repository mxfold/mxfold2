"""Check the native Zuker and LinFold masks, Turner scores and traceback counts."""
from itertools import product
import unittest

import torch

from mxfold2 import nucleosides as nuc
from mxfold2.fold.linfoldv import LinFoldV
from mxfold2.fold.rnafold import RNAFold


def fold(model, seq, param, position_scores, constraint=None):
    model.fold_wrapper.compute_viterbi(
        seq, param, allowed_pairs=model.allowed_pairs, pairing_rules=model.pairing_rules,
        paired_position_scores=position_scores, constraint=constraint,
    )
    score, structure, _ = model.fold_wrapper.traceback_viterbi()
    return score, structure


def endpoints(model, param, a, b):
    return fold(model, a + "AAAA" + b, param, [10., -100., -100., -100., -100., 10.])


def params(model):
    return model.make_param_on_cpu(model.make_param(["AAAAAA"])[0])


class ModifiedPairingTest(unittest.TestCase):
    def setUp(self):
        previous = nuc.active_nucleosides
        self.addCleanup(setattr, nuc, "active_nucleosides", previous)
        nuc.set_active_nucleosides()

    def test_case_and_standard_mask(self):
        self.assertEqual(nuc.normalize_seq("aCgUtTBLblѢζ"), "ACGUtTBLblѢζ")
        self.assertEqual(nuc.get_modified_positions("aCgUtT"), {5, 6})
        self.assertEqual(nuc.get_canonical_base("T"), "U")
        self.assertEqual(nuc.get_canonical_base("t"), "t")
        for cls, extended in product((RNAFold, LinFoldV), (False, True)):
            m = cls(use_fp=extended)
            p = params(m)
            for a, b in product("ACGUacgu", repeat=2):
                allowed = (a+b).upper() in {"AU", "UA", "GC", "CG", "GU", "UG"}
                self.assertEqual(endpoints(m, p, a, b)[1] == "(....)", allowed, a+b)

    def test_stem_specificity(self):
        # Each family inherits the parent rule unless its pairing face differs
        # or the stem model deliberately excludes it.
        parent_pairs = {"A": "U", "C": "G", "G": "CU", "U": "AG"}
        families = {
            "IШ": ("A", "CU"),         # I and Im
            "ѢœOξ": ("A", ""),         # N1-methylated A or I
            "ζη": ("A", ""),           # N6,N6-dimethyl-A
            "6eE[ÿ«≡√≈": ("A", ""),    # t6A and carbamoyl relatives
            "Щμβ": ("C", ""),          # m3C and N4,N4-dimethyl-C
            "}¿": ("C", ""),           # lysidine and agmatidine
            "Kε": ("G", ""),           # m1G and m1Gm
            "WYy¥šΩ†€⇑∑⊆⊇": ("G", ""),  # wyosine family
            "R|∠": ("G", "U"),         # N2,N2-dimethyl-G
            "δσƑXÞαÐ": ("U", ""),      # N3 substituents
            "Dρ": ("U", ""),           # dihydrouridines
            "ΓΔfh": ("U", "G"),        # S-geranylated 2-thiouridines
        }
        exceptions = {c: rule for codes, rule in families.items() for c in codes}
        for db, overrides in (
            (nuc.modomics_nucleosides, exceptions),
            (nuc.supported_nucleosides, {"I": ("A", "CU"), "D": ("U", "")}),
        ):
            self.assertLessEqual(overrides.keys(), db.keys())
            for code, base in db.items():
                expected = overrides.get(code, (base.origin, parent_pairs[base.origin]))
                self.assertEqual((base.origin, base.pairedwith), expected, base.description)

    def test_single_modification_obeys_dictionary(self):
        for cls, vienna in product((RNAFold, LinFoldV), (False, True)):
            nuc.set_active_nucleosides(vienna)
            m = cls(use_extended_vocab=True)
            p = params(m)
            for x, base in nuc.active_nucleosides.items():
                if x in "ACGU":
                    continue
                for y in "ACGU":
                    for a, b in ((x, y), (y.lower(), x)):
                        self.assertEqual(endpoints(m, p, a, b)[1] == "(....)",
                                         y in base.pairedwith, (cls, a, b))

    def test_intersection_and_explicit_denial(self):
        for cls in (RNAFold, LinFoldV):
            m = cls(use_fp=True)
            p = params(m)
            # Include ASCII/ASCII, Unicode/Unicode, mixed, and one-sided support.
            for x, y in product("LBl?KѢζЩPЖ]T2I", repeat=2):
                left, right = nuc.active_nucleosides[x], nuc.active_nucleosides[y]
                allowed = right.origin in left.pairedwith and left.origin in right.pairedwith
                self.assertEqual(endpoints(m, p, x, y)[1] == "(....)", allowed, (cls, x, y))
            self.assertEqual(endpoints(m, p, "t", "A")[1], "......")
            self.assertEqual(endpoints(m, p, "B", "L")[1], "(....)")
            m.pairing_rules["B", "L"] = False
            self.assertEqual(endpoints(m, p, "L", "B")[1], "......")
            # A true entry for the reverse orientation cannot undo a denial.
            m.pairing_rules["L", "C"] = False
            self.assertTrue(m.pairing_rules["C", "L"])
            self.assertEqual(endpoints(m, p, "C", "L")[1], "......")

    def test_forced_pair_still_obeys_dictionary(self):
        for cls in (RNAFold, LinFoldV):
            m = cls(use_fp=True)
            for a, b, expected in (("Ѣ", "U", "......"), ("Ж", "U", "(....)"),
                                   ("A", "Ѣ", "......"), ("Ѣ", "G", "......"),
                                   ("I", "A", "......"), ("I", "U", "(....)"),
                                   ("U", "P", "......"), ("P", "P", "......"),
                                   ("l", "C", "......"), ("L", "C", "(....)")):
                _, db = fold(m, a + "AAAA" + b, params(m), [0.] * 6, [0, 6, 0, 0, 0, 0, 1])
                self.assertEqual(db, expected, (cls, a, b))

    def test_mode_switch(self):
        # 6 means t6A (no direct partners) in the default dictionary, m6A in Vienna.
        for vienna in (False, True, False):
            nuc.set_active_nucleosides(vienna)
            m = RNAFold(use_fp=True)
            self.assertEqual(endpoints(m, params(m), "6", "U")[1] == "(....)", vienna)

    @torch.no_grad()
    def test_oriented_energy_and_counts(self):
        for cls in (RNAFold, LinFoldV):
            m = cls(use_fp=True)
            for i in range(1, 7):
                m.score_mismatch_hairpin[i].fill_(2 ** i)
            # I-C uses AU and GC, C-I uses CG and UA. GU keeps its own type.
            for a, b, types in [("I", "C", (5, 2)), ("C", "I", (1, 6)),
                                ("P", "G", (4,)), ("L", "U", (3,)),
                                ("Ж", "P", (5,))]:
                p = params(m)
                score, db = endpoints(m, p, a, b)
                self.assertEqual(db, "(....)")
                self.assertEqual(score, 20 + sum(2 ** t for t in types) / len(types))
                expected = torch.zeros(8)
                for t in types:
                    expected[t] += 1 / len(types)
                torch.testing.assert_close(p["count_mismatch_hairpin"][:, 1, 1], expected)

    @torch.no_grad()
    def test_two_ambiguous_pairs(self):
        # Nested I-C pairs. The inner pair is indexed in the opposite direction.
        for seq, field in (("IIAAAACC", "stack"), ("IAIAAAACAC", "int11")):
            m = RNAFold(use_fp=True)
            matrix = getattr(m, "score_" + field)
            for i, j in product((5, 2), (1, 6)):
                matrix[i, j].fill_(i * 10 + j)
            p = params(m)
            inner = seq.rindex("I")
            bonus = [10. if base in "IC" else -100. for base in seq]
            score, db = fold(m, seq, p, bonus)
            self.assertEqual(db, "(" + "." * (inner-1) + "(....)" + "." * (inner-1) + ")")
            self.assertEqual(score, 40 + (51 + 56 + 21 + 26) / 4)
            counts = p["count_" + field].reshape(8, 8, -1).sum(dim=-1)
            for i, j in product((5, 2), (1, 6)):
                self.assertEqual(counts[i, j].item(), 0.25)
            self.assertEqual(counts.sum().item(), 1)
