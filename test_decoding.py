"""Geometry, data partition and regression checks for the synthetic example."""

import unittest

import numpy as np

from decoding import CLASSES, PCA, UNITS, experiment, predict, simulate


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.train, self.test, self.signal = simulate(11)
        self.x = self.train.responses(5)
        self.z = self.test.responses(5)
        self.pca = PCA.fit(self.x)

    def test_balanced_independent_draws(self):
        self.assertEqual(self.x.shape, (640, UNITS))
        self.assertEqual(self.z.shape, (400, UNITS))
        np.testing.assert_array_equal(np.bincount(self.train.labels), [80] * CLASSES)
        np.testing.assert_array_equal(np.bincount(self.test.labels), [50] * CLASSES)
        self.assertFalse(np.shares_memory(self.x, self.z))
        self.assertEqual(len(np.unique(np.vstack([self.x, self.z]), axis=0)), 1040)

    def test_loading_geometry(self):
        np.testing.assert_allclose(self.signal.T @ self.signal, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(self.train.nuisance @ self.signal, 0, atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(self.train.nuisance), 4)

    def test_repeatability(self):
        train, test, _ = simulate(11)
        np.testing.assert_array_equal(train.responses(5), self.x)
        np.testing.assert_array_equal(test.responses(5), self.z)

    def test_training_centre_used_for_future_points(self):
        self.assertEqual(self.pca.rank_for(.95), 4)
        centred = self.pca.project(self.x, 6)
        np.testing.assert_allclose(centred.mean(axis=0), 0, atol=1e-12)
        point = self.z[:1]
        result = self.pca.project(point, 6)
        np.testing.assert_allclose(result, self.pca.project(self.z, 6)[:1], atol=1e-12)
        self.assertGreater(np.linalg.norm(result), 0.01)

    def test_minimum_rank_and_energy(self):
        for threshold in (.1, .5, .95, 1):
            k = self.pca.rank_for(threshold)
            self.assertGreaterEqual(self.pca.cumulative[k - 1], threshold)
            if k > 1:
                self.assertLess(self.pca.cumulative[k - 2], threshold)
            energy = np.linalg.norm(self.pca.project(self.x, k)) ** 2
            total = np.linalg.norm(self.x - self.x.mean(axis=0)) ** 2
            self.assertAlmostEqual(energy / total, self.pca.cumulative[k - 1])

    def test_invalid_pca_inputs(self):
        for t in (-1, 0, 1.1):
            with self.assertRaises(ValueError):
                self.pca.rank_for(t)
        for r in (0, UNITS + 1):
            with self.assertRaises(ValueError):
                self.pca.project(self.x, r)
        with self.assertRaises(ValueError):
            PCA.fit(np.ones((10, 3)))

    def test_one_dimensional_decision(self):
        x = np.array([[-3.], [-1.], [1.], [3.]])
        labels = np.array([7, 7, 9, 9])
        out = predict(x, labels, np.array([[-0.01], [0.1]]))
        np.testing.assert_array_equal(out, [7, 9])

    def test_full_rank_matches_raw_features(self):
        predicted = predict(self.x, self.train.labels, self.z)
        rotated = predict(self.pca.project(self.x, UNITS), self.train.labels,
                          self.pca.project(self.z, UNITS))
        np.testing.assert_array_equal(predicted, rotated)

    def test_low_and_high_gain_controls(self):
        result = experiment(repeats=4)
        sweep = result["gain_sweep"]
        self.assertGreater(sweep[0]["pca95"]["mean"], .78)
        self.assertLess(sweep[-1]["pca95"]["mean"], .18)
        self.assertGreater(sweep[-1]["six"]["mean"], .8)
        six = next(row for row in result["rank_sweep"] if row["rank"] == 6)
        self.assertLess(six["shuffled"]["mean"], .22)
        self.assertGreater(six["signal"]["mean"], .98)
        self.assertEqual(six["accuracy"], sweep[-1]["six"])


if __name__ == "__main__":
    unittest.main()
