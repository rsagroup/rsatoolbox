"""Tests for pool_rdm, which combines several RDMs into one
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_almost_equal


class TestPoolRdm(TestCase):

    def test_cosine_cov_sigma_k(self):
        """Pooling with cosine_cov takes sigma_k into account

        pool_rdm returns the RDM that is, on average, most similar to the
        input RDMs under the chosen comparison method. For the whitened cosine
        similarity (cosine_cov), that is the average of the input RDMs after
        each has been scaled to length 1. Length here is measured with the
        inverse of V, the covariance of the dissimilarity estimates, and V is
        computed from sigma_k. So a sigma_k other than the identity changes
        the scaling, and with it the pooled RDM.

        The example uses 3 conditions and a sigma_k with unequal variances and
        correlated noise.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.util.pooling import pool_rdm
        dissimilarities = np.random.default_rng(0).random((2, 3))
        sigma_k = np.array([[1, .3, 0], [.3, 2, .1], [0, .1, .5]])
        v_inv = np.linalg.inv(get_v(3, sigma_k=sigma_k).toarray())
        norms = np.sqrt(np.einsum('ij,jk,ik->i', dissimilarities, v_inv, dissimilarities))
        expected = (dissimilarities / norms[:, None]).mean(axis=0)
        pooled = pool_rdm(RDMs(dissimilarities), method='cosine_cov', sigma_k=sigma_k)
        assert_array_almost_equal(pooled.dissimilarities[0], expected)

    def test_corr_cov_sigma_k(self):
        """Pooling with corr_cov takes sigma_k into account

        As in test_cosine_cov_sigma_k, the input RDMs are scaled to length 1,
        measured with the inverse of V computed from sigma_k, and averaged.
        Two steps differ, because a correlation ignores both the mean and an
        added constant:

        - each input RDM's mean is subtracted before scaling;
        - the average is shifted so that its smallest dissimilarity is 0.01,
          which keeps the pooled dissimilarities positive.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.util.pooling import pool_rdm
        dissimilarities = np.random.default_rng(0).random((2, 3))
        sigma_k = np.array([[1, .3, 0], [.3, 2, .1], [0, .1, .5]])
        v_inv = np.linalg.inv(get_v(3, sigma_k=sigma_k).toarray())
        centered = dissimilarities - dissimilarities.mean(axis=1, keepdims=True)
        norms = np.sqrt(np.einsum('ij,jk,ik->i', centered, v_inv, centered))
        average = (centered / norms[:, None]).mean(axis=0)
        expected = average - average.min() + 0.01
        pooled = pool_rdm(RDMs(dissimilarities), method='corr_cov', sigma_k=sigma_k)
        assert_array_almost_equal(pooled.dissimilarities[0], expected)
