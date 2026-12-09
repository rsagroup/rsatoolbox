"""Tests for comparing kernel matrices (RKMs) with compare"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestCompareRKMs(TestCase):

    def test_diagonal_is_compared(self):
        """Comparisons between kernel matrices include the diagonal

        Two kernel matrices of two patterns that differ only in their
        diagonal, (1, 0, 0) and (0, 0, 1) as vectors, have a cosine similarity
        of 0, while their off-diagonal entries are equal.
        """
        from rsatoolbox.rdm.compare import compare
        from rsatoolbox.rdm.rkms import RKMs
        rkms1 = RKMs(np.array([[1., 0., 0.]]))
        rkms2 = RKMs(np.array([[0., 0., 1.]]))
        assert_allclose(compare(rkms1, rkms2, method='cosine'), [[0]])

    def test_rdms_with_rkms(self):
        """RDMs can't be compared with kernel matrices

        Also not when their vectors happen to have the same length: an RDM of
        5 conditions and a kernel matrix of 4 conditions both have 10 entries.
        """
        from rsatoolbox.rdm.compare import compare
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.rkms import RKMs
        rdms = RDMs(np.ones((1, 10)))
        rkms = RKMs(np.ones((1, 10)))
        for method in ['cosine', 'corr', 'spearman']:
            with self.assertRaisesRegex(TypeError, 'RKMs', msg=method):
                compare(rdms, rkms, method=method)
            with self.assertRaisesRegex(TypeError, 'RKMs', msg=method):
                compare(rkms, rdms, method=method)

    def test_methods_only_for_rdms(self):
        """The whitened, Riemannian and Bures comparisons aren't implemented for kernel matrices

        They assume the inputs are RDMs: the whitened comparisons use the
        covariance of dissimilarity estimates, the others first turn the RDMs
        into kernel matrices.
        """
        from rsatoolbox.rdm.compare import compare
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(np.random.default_rng(0).random((2, 10)))
        for method in ['corr_cov', 'cosine_cov', 'neg_riem_dist', 'bures', 'bures_metric']:
            with self.assertRaisesRegex(NotImplementedError, 'RKMs', msg=method):
                compare(rkms, rkms, method=method)
