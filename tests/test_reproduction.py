"""Regression tests for the shipped evidence and replay plumbing."""
import math
import unittest
from sem_acquisition.audit import verify, KEYS
from sem_acquisition.reproduce import compare, verify_inputs

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = verify()

    def test_manifest(self):
        verify_inputs()

    def test_population(self):
        self.assertEqual(self.metrics["cases"], 133)
        self.assertEqual(self.metrics["physical_rois"], 12)
        self.assertEqual(self.metrics["specimen_states"], 3)
        self.assertEqual(self.metrics["acquired"], 36)

    def test_acquisition_confusion(self):
        matrices = self.metrics["matrices"]
        self.assertEqual([matrices["benefit_any_positive"][k]["n"] for k in KEYS], [21,15,44,53])
        self.assertEqual([matrices["benefit_cost_adjusted"][k]["n"] for k in KEYS], [20,16,30,67])

    def test_matched_cost_and_error(self):
        d = self.metrics
        self.assertTrue(math.isclose(d["adaptive_relative_cost"], d["matched_random_relative_cost"], abs_tol=1e-10))
        self.assertAlmostEqual(d["initial_mae_pp"], 6.755939756178294)
        self.assertAlmostEqual(d["adaptive_mae_pp"], 5.7172861966219815)
        self.assertLess(d["adaptive_mae_pp"], d["matched_random_mae_pp"])

    def test_tolerance_counts(self):
        self.assertEqual(self.metrics["within_5pp_initial"], 79)
        self.assertEqual(self.metrics["within_5pp_final"], 83)

    def test_compare_accepts_timing_and_tiny_roundoff(self):
        compare({"score": 1.0, "elapsed": 0.1}, {"score": 1.000000001, "elapsed": 4.0})

    def test_compare_rejects_changed_score(self):
        with self.assertRaises(AssertionError):
            compare({"score": 1.0}, {"score": 1.1})

if __name__ == "__main__":
    unittest.main()
