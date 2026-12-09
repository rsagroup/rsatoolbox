"""Tests for estimating sigma_k, the noise covariance between conditions,
from measurements
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestSigmaK(TestCase):

    def test_order_string_labels(self):
        """Conditions are sorted by label, as in the RDMs from calc_rdm

        One channel, two folds, conditions measured in the order c, a, d, b.
        Each condition deviates from its mean by +s in one fold and -s in the
        other, with s = 1, 2, 3, 4 for a, b, c, d, so sigma_k = 2 s s'.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import sigmak_from_measurements
        s = np.array([3., 1., 4., 2.])  # c, a, d, b
        ds = Dataset(np.concatenate([s, -s]).reshape(-1, 1),
                     obs_descriptors={'stim': ['c', 'a', 'd', 'b'] * 2,
                                      'fold': [0] * 4 + [1] * 4})
        sigma_k = sigmak_from_measurements(ds, 'stim', 'fold')
        assert_allclose(sigma_k, 2 * np.outer([1, 2, 3, 4], [1, 2, 3, 4]))

    def test_order_integer_labels(self):
        """As test_order_string_labels, with labels 2, 0, 3, 1"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import sigmak_from_measurements
        s = np.array([3., 1., 4., 2.])  # 2, 0, 3, 1
        ds = Dataset(np.concatenate([s, -s]).reshape(-1, 1),
                     obs_descriptors={'stim': [2, 0, 3, 1] * 2,
                                      'fold': [0] * 4 + [1] * 4})
        sigma_k = sigmak_from_measurements(ds, 'stim', 'fold')
        assert_allclose(sigma_k, 2 * np.outer([1, 2, 3, 4], [1, 2, 3, 4]))
