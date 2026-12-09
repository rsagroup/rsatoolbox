"""Acceptance tests for the inner products between condition patterns

The examples use three conditions with two channels and one observation each,
a = (1, 0), b = (1, 1) and c = (0, 2), so the expected values can be checked
by hand.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestDotproductAcceptance(TestCase):

    def test_inner_products(self):
        """The inner product of each pair of condition patterns

        a.b = 1*1 + 0*1 = 1, a.c = 1*0 + 0*2 = 0 and b.c = 1*0 + 1*2 = 2.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm_dotproduct
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rdms = calc_rdm_dotproduct(dataset, descriptor='conds')
        assert_allclose(rdms.get_vectors(), [[1, 0, 2]])

    def test_inner_products_remove_mean(self):
        """With remove_mean, each pattern's mean across channels is removed first

        a becomes (1/2, -1/2), b becomes (0, 0) and c becomes (-1, 1), so
        a.b = 0, a.c = -1/2 - 1/2 = -1 and b.c = 0.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm_dotproduct
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rdms = calc_rdm_dotproduct(dataset, descriptor='conds', remove_mean=True)
        assert_allclose(rdms.get_vectors(), [[0, -1, 0]])
