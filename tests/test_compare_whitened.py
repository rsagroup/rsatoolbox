"""Tests for the whitened RDM comparisons (corr_cov and cosine_cov) with a
noise model supplied by the user
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_almost_equal


class TestCompareWhitened(TestCase):

    def test_sigma_k_and_v_agree(self):
        """Passing sigma_k gives the same result as passing the V made from it

        The whitened comparisons accept the noise model in two forms: sigma_k,
        the noise covariance between the conditions, or V, the covariance of
        the dissimilarity estimates. Given sigma_k, compare computes V with
        get_v, so both forms must give the same similarities.

        The example uses 4 conditions, a sigma_k with unequal variances and
        correlated noise, and several RDMs on each side, so that every pair of
        RDMs is compared.
        """
        from rsatoolbox.rdm.compare import compare, get_v
        from rsatoolbox.rdm.rdms import RDMs
        rng = np.random.default_rng(0)
        rdms1 = RDMs(rng.random((2, 6)))
        rdms2 = RDMs(rng.random((3, 6)))
        sigma_k = np.array([[1, .3, 0, 0],
                            [.3, 2, .1, 0],
                            [0, .1, .5, 0],
                            [0, 0, 0, 1]])
        v = get_v(4, sigma_k=sigma_k)
        for method in ['corr_cov', 'cosine_cov']:
            assert_array_almost_equal(
                compare(rdms1, rdms2, method=method, sigma_k=sigma_k),
                compare(rdms1, rdms2, method=method, v=v))

    def test_sigma_k_and_v_together(self):
        """Passing both sigma_k and v is an error

        The two describe the same noise model in different forms. If both
        are given, it's unclear which one should be used.
        """
        from rsatoolbox.rdm.compare import compare, get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(np.random.default_rng(0).random((2, 6)))
        for method in ['corr_cov', 'cosine_cov']:
            with self.assertRaises(ValueError):
                compare(rdms, rdms, method=method, sigma_k=np.eye(4), v=get_v(4))

    def test_arrays_and_rdms_agree(self):
        """Plain arrays of dissimilarity vectors give the same result as RDMs

        compare also accepts numpy arrays (one row per RDM) instead of RDMs
        objects. Checked with the default noise model and with a given V.
        """
        from rsatoolbox.rdm.compare import compare, get_v
        from rsatoolbox.rdm.rdms import RDMs
        rng = np.random.default_rng(0)
        vectors1 = rng.random((2, 6))
        vectors2 = rng.random((3, 6))
        for v in [None, get_v(4)]:
            for method in ['corr_cov', 'cosine_cov']:
                assert_array_almost_equal(
                    compare(vectors1, vectors2, method=method, v=v),
                    compare(RDMs(vectors1), RDMs(vectors2), method=method, v=v))
