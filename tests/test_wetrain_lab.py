import unittest
from fractions import Fraction

from wetrain_lab import (
    ACC_BLOCKED, ACC_PLATEAU, ACC_RELAXED, ADAPTER_TARGETS,
    BLOCKED_LR_PROPOSALS, DISCREPANCY_AFTER, DISCREPANCY_BEFORE,
    GATE_ACCURACY_DELTA_PP, GATE_REJECTS, GATE_STEPS, PROXY_TARGETS,
    SFT_RUNS, error_cut, gap_recovered, prob_all, ratio,
    relative_delta_pp, rounding_ratio_bounds, share, ulp_ratio, wilson,
)


class TestWetrainLab(unittest.TestCase):
    def test_proxy_share(self):
        self.assertEqual(share(PROXY_TARGETS, ADAPTER_TARGETS), Fraction(12, 19))
        self.assertEqual(ADAPTER_TARGETS - PROXY_TARGETS, 7)
        self.assertAlmostEqual(float(share(7, 19) * 100), 36.84, places=2)

    def test_disagreement_wilson(self):
        lo, hi = wilson(3, 3)
        self.assertAlmostEqual(lo, 0.4385, places=3)
        self.assertEqual(hi, 1.0)

    def test_disagreement_toy(self):
        self.assertEqual(prob_all(3, Fraction(1, 2)), Fraction(1, 8))
        self.assertAlmostEqual(float(prob_all(3, Fraction(7, 10))), 0.343)

    def test_discrepancy_zero(self):
        self.assertEqual(DISCREPANCY_AFTER, 0)
        self.assertEqual(
            (DISCREPANCY_BEFORE - DISCREPANCY_AFTER) / DISCREPANCY_BEFORE, 1)

    def test_discrepancy_scale_toy(self):
        # 4,61e-5 = 0,00461% của thang 1,0
        self.assertEqual(DISCREPANCY_BEFORE * 100, Fraction(461, 100_000))
        self.assertAlmostEqual(float(ulp_ratio(DISCREPANCY_BEFORE, 23)), 386.71, places=2)
        self.assertAlmostEqual(float(ulp_ratio(DISCREPANCY_BEFORE, 10)), 0.0472, places=4)
        self.assertAlmostEqual(float(ulp_ratio(DISCREPANCY_BEFORE, 7)), 0.0059, places=4)

    def test_gate_never_rejects(self):
        self.assertEqual(GATE_REJECTS, 0)
        self.assertEqual(GATE_STEPS // 3, 60)  # trung bình 60 bước/run
        lo, hi = wilson(0, GATE_STEPS)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0209, places=3)  # trần Wilson ~2,09%
        self.assertAlmostEqual(3 / GATE_STEPS, 0.0167, places=3)  # rule of three

    def test_gate_delta_relative_toy(self):
        self.assertEqual(relative_delta_pp(GATE_ACCURACY_DELTA_PP, Fraction(20)),
                         Fraction(13, 100))
        self.assertEqual(relative_delta_pp(GATE_ACCURACY_DELTA_PP, Fraction(50)),
                         Fraction(52, 1000))

    def test_blocked_proposals(self):
        lo, hi = wilson(BLOCKED_LR_PROPOSALS, BLOCKED_LR_PROPOSALS)
        self.assertAlmostEqual(lo, 0.8318, places=3)
        self.assertAlmostEqual(float(prob_all(19, Fraction(9, 10))), 0.1351, places=3)
        self.assertEqual(share(BLOCKED_LR_PROPOSALS, SFT_RUNS), Fraction(19, 72))

    def test_accuracy_ratios(self):
        self.assertEqual(ratio(ACC_RELAXED, ACC_BLOCKED), Fraction(361, 89))
        self.assertAlmostEqual(float(ratio(ACC_RELAXED, ACC_BLOCKED)), 4.056, places=3)
        self.assertEqual(ratio(ACC_PLATEAU, ACC_RELAXED), Fraction(461, 361))
        self.assertAlmostEqual(float(ratio(ACC_PLATEAU, ACC_BLOCKED)), 5.180, places=3)

    def test_accuracy_pp_diffs(self):
        self.assertEqual(ACC_RELAXED - ACC_BLOCKED, Fraction(816, 100))
        self.assertEqual(ACC_PLATEAU - ACC_RELAXED, Fraction(3))  # đúng 3,00 điểm
        self.assertEqual(ACC_PLATEAU - ACC_BLOCKED, Fraction(1116, 100))

    def test_gap_recovered(self):
        g = gap_recovered(ACC_BLOCKED, ACC_RELAXED, ACC_PLATEAU)
        self.assertEqual(g, Fraction(68, 93))
        self.assertAlmostEqual(float(g * 100), 73.12, places=2)
        self.assertEqual(1 - g, Fraction(25, 93))

    def test_error_cuts(self):
        self.assertAlmostEqual(float(error_cut(ACC_BLOCKED, ACC_RELAXED) * 100),
                               8.38, places=2)
        self.assertAlmostEqual(float(error_cut(ACC_BLOCKED, ACC_PLATEAU) * 100),
                               11.47, places=2)
        self.assertAlmostEqual(float(error_cut(ACC_RELAXED, ACC_PLATEAU) * 100),
                               3.36, places=2)

    def test_rounding_bounds(self):
        lo, hi = rounding_ratio_bounds(ACC_RELAXED, ACC_BLOCKED)
        self.assertAlmostEqual(float(lo), 4.047, places=3)
        self.assertAlmostEqual(float(hi), 4.066, places=3)

    def test_relaxed_still_below_plateau(self):
        self.assertLess(ACC_RELAXED, ACC_PLATEAU)
        self.assertLess(ACC_BLOCKED, ACC_RELAXED)


if __name__ == "__main__":
    unittest.main()
