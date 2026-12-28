"""Public tests use mathematical fixtures, never patient records."""

import unittest
from pathlib import Path

import numpy as np

from src.reliability import (
    coverage,
    overlap,
    paired_accuracy,
    patient_cutoff,
    prediction_sets,
)


class ReliabilityTests(unittest.TestCase):
    def test_finite_sample_rank(self):
        p = [[0.9, 0.1], [0.8, 0.2], [0.65, 0.35], [0.4, 0.6]]
        self.assertAlmostEqual(patient_cutoff(p, [0] * 4, range(4), 0.4), 0.35)
        self.assertEqual(patient_cutoff(p, [0] * 4, range(4), 0.1), 1.0)

    def test_worst_in_group(self):
        p = [[0.99, 0.01], [0.2, 0.8], [0.5, 0.5]]
        self.assertAlmostEqual(patient_cutoff(p, [0] * 3, ["a", "a", "b"], 0.5), 0.8)

    def test_boundary_and_abstention(self):
        sets = prediction_sets([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]], 0.25)
        stats = coverage(sets, [0, 1, 1], [1, 1, 2])
        self.assertEqual(stats["empty"], 1)
        self.assertEqual(stats["patient_coverage"], 0.5)
        self.assertAlmostEqual(stats["image_coverage"], 2 / 3)

    def test_invalid(self):
        for p in [[[0.1, 0.2]], [[np.nan, 0.4]], [[2, -1]]]:
            with self.assertRaises(ValueError):
                prediction_sets(p, 0.5)
        with self.assertRaises(ValueError):
            patient_cutoff([[0.5, 0.5]], [0], [None])
        with self.assertRaises(ValueError):
            patient_cutoff([[0.5, 0.5]], [2], [1])

    def test_paired_cluster(self):
        r = paired_accuracy([1, 1, 0], [1, 1, 0], [0, 0, 0], [2, 2, 3], draws=500)
        self.assertEqual(r["patients"], 2)
        self.assertAlmostEqual(r["delta"], 2 / 3)
        self.assertEqual(r["p_two_sided"], 1)
        self.assertEqual(r["ci95"], [0.0, 1.0])

    def test_permutation_reproducible(self):
        y = np.ones(12)
        args = (y, y, 1 - y, np.arange(12))
        r = paired_accuracy(*args)
        self.assertEqual(r, paired_accuracy(*args))
        self.assertLess(r["p_two_sided"], 0.01)
        self.assertEqual(r["ci95"], [1.0, 1.0])

    def test_heatmaps(self):
        a = np.arange(100).reshape(10, 10)
        self.assertEqual(overlap(a, a), 1)
        self.assertEqual(overlap(a, a[::-1]), 0)
        self.assertIsNone(overlap(a, np.zeros_like(a)))

    def test_notebook_contract(self):
        import nbformat

        path = (
            Path(__file__).resolve().parents[1] / "notebooks/DermaFusionX_Master.ipynb"
        )
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for i, cell in enumerate(book.cells):
            if cell.cell_type == "code":
                self.assertGreater(i, 0)
                self.assertEqual(book.cells[i - 1].cell_type, "markdown")
                compile(cell.source, str(path), "exec")
                self.assertFalse(cell.outputs)


if __name__ == "__main__":
    unittest.main()
