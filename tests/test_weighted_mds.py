#!/usr/bin/env python3
"""Regression tests for the weighted MDS Guttman transform.

The weighted branch of ``_smacof_single`` used to build the ``V`` matrix with a
Python double loop over every unordered point pair, each step allocating and
outer-producting a full ``(n, n)`` array -- O(n^4) overall.  ``V`` is the graph
Laplacian of ``weight`` and is now built in O(n^2) with plain numpy.  These
tests pin that implementation to the original loop for arbitrary symmetric
weights, including non-zero diagonals (which the naive ``diag(sum) - weight``
shortcut would get wrong).
"""

import importlib.util
import pathlib
import unittest

import numpy as np

try:
    from rsatoolbox.util.weighted_mds import _smacof_single, _weighted_laplacian
except ImportError:
    # Allow running this module against a source tree without built Cython
    # extensions: load weighted_mds.py directly, bypassing the package __init__.
    _path = (
        pathlib.Path(__file__).resolve().parents[1]
        / 'src'
        / 'rsatoolbox'
        / 'util'
        / 'weighted_mds.py'
    )
    _spec = importlib.util.spec_from_file_location('weighted_mds', _path)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _smacof_single = _module._smacof_single
    _weighted_laplacian = _module._weighted_laplacian


def _reference_V(weight):
    """Original O(n^4) loop, kept as an independent reference implementation."""
    n_samples = weight.shape[0]
    V = np.zeros((n_samples, n_samples))
    for nn in range(n_samples):
        for mm in range(nn, n_samples):
            v = np.zeros((n_samples, 1))
            v[nn], v[mm] = 1, -1
            V += weight[nn, mm] * np.dot(v, v.T)
    return V


class TestWeightedLaplacian(unittest.TestCase):
    """The vectorized V must match the original loop for any symmetric weight."""

    def test_matches_loop_zero_diagonal(self):
        rng = np.random.default_rng(0)
        for n in (2, 5, 17, 40):
            w = rng.random((n, n))
            w = (w + w.T) / 2
            np.fill_diagonal(w, 0.0)
            np.testing.assert_allclose(_weighted_laplacian(w), _reference_V(w), rtol=0, atol=1e-12)

    def test_matches_loop_nonzero_diagonal(self):
        # The loop's nn == mm step adds +w[i, i] to V[i, i]; dropping that
        # diagonal compensation changes the Guttman transform.  Pin it here.
        rng = np.random.default_rng(1)
        for n in (3, 8, 25):
            w = rng.random((n, n))
            w = (w + w.T) / 2  # diagonal intentionally left non-zero
            np.testing.assert_allclose(_weighted_laplacian(w), _reference_V(w), rtol=0, atol=1e-12)

    def test_naive_shortcut_is_wrong_for_nonzero_diagonal(self):
        # Guard against replacing the implementation with the tempting but
        # incorrect ``diag(weight.sum(axis=1)) - weight`` shortcut.
        w = np.array([[2.0, 0.5], [0.5, 3.0]])
        naive = np.diag(w.sum(axis=1)) - w
        self.assertFalse(np.allclose(naive, _reference_V(w)))
        np.testing.assert_allclose(_weighted_laplacian(w), _reference_V(w), rtol=0, atol=1e-12)

    def test_symmetric_and_positive_diagonal_weight(self):
        rng = np.random.default_rng(2)
        n = 12
        w = rng.random((n, n))
        w = (w + w.T) / 2
        w += np.eye(n) * 4.0
        expected = _reference_V(w)
        actual = _weighted_laplacian(w)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, actual.T, rtol=0, atol=0)


class TestSmacofWeightedEndToEnd(unittest.TestCase):
    """Full SMACOF output is unchanged by the vectorization."""

    def _make_problem(self, n, seed):
        rng = np.random.default_rng(seed)
        points = rng.random((n, 2)) * 10
        dis = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
        w = rng.random((n, n))
        w = (w + w.T) / 2
        np.fill_diagonal(w, 0.0)
        init = points + rng.normal(0, 0.3, points.shape)
        return dis, w, init

    def test_full_output_matches_original_loop(self):
        # Compare against a from-scratch SMACOF that builds V with the loop.
        for n in (20, 35):
            dis, w, init = self._make_problem(n, seed=7)
            X_fast, stress_fast, niter_fast = _smacof_single(
                dis, init=init.copy(), weight=w, max_iter=300, random_state=0
            )
            X_ref, stress_ref, niter_ref = self._smacof_reference(
                dis, init=init.copy(), weight=w, max_iter=300
            )
            self.assertEqual(niter_fast, niter_ref)
            self.assertAlmostEqual(stress_fast, stress_ref, places=10)
            np.testing.assert_allclose(X_fast, X_ref, rtol=1e-10, atol=1e-10)

    @staticmethod
    def _smacof_reference(dissimilarities, init, weight, max_iter=300, eps=1e-3):
        """Standalone SMACOF that builds V with the original loop."""
        from sklearn.metrics import euclidean_distances

        dissim = dissimilarities
        X = init.copy()
        old_stress = None
        for it in range(max_iter):
            dis = euclidean_distances(X)
            disparities = dissim
            stress = ((dis.ravel() - disparities.ravel()) ** 2).sum() / 2
            dis[dis == 0] = 1e-5
            ratio = weight * disparities / dis
            B = -ratio
            B[np.arange(len(B)), np.arange(len(B))] += ratio.sum(axis=1)
            V = _reference_V(weight)
            X = np.dot(np.linalg.pinv(V), np.dot(B, X))
            norm = np.sqrt((X**2).sum(axis=1)).sum()
            if old_stress is not None and (old_stress - stress / norm) < eps:
                break
            old_stress = stress / norm
        else:
            raise ValueError('No iterations, max_iter must be > 0')
        return X, stress, it + 1


if __name__ == '__main__':
    unittest.main()
