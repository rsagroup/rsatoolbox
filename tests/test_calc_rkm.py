"""Tests for calc_rkm, which computes kernel matrices from a dataset

Most examples use three conditions with two channels, a = (1, 0), b = (1, 1)
and c = (0, 2), so the expected values can be checked by hand.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestCalcRkm(TestCase):

    def test_inner_products(self):
        """The kernel matrix holds the inner products of each pair of patterns

        Off the diagonal, a.b = 1, a.c = 0 and b.c = 2. On the diagonal, each
        pattern's inner product with itself, its squared norm: 1, 2 and 4.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rkms = calc_rkm(dataset, descriptor='conds')
        assert_allclose(rkms.get_matrices()[0], [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])

    def test_inner_products_remove_mean(self):
        """With remove_mean, each pattern's mean across channels is removed first

        a becomes (1/2, -1/2), b becomes (0, 0) and c becomes (-1, 1). So b has
        a zero row and column, a.c = -1, and the squared norms are 1/2, 0 and 2.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        from rsatoolbox.rdm.measures import InnerProduct
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rkms = calc_rkm(dataset, method=InnerProduct(remove_mean=True), descriptor='conds')
        assert_allclose(rkms.get_matrices()[0], [
            [1 / 2, 0, -1],
            [0, 0, 0],
            [-1, 0, 2],
        ])

    def test_averages_observations_per_condition(self):
        """Observations of the same condition are averaged before the inner products

        a is measured twice, as (2, 0) and (0, 0), which average to (1, 0), so
        the kernel matrix is the same as in test_inner_products.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        dataset = Dataset(
            np.array([[2., 0.], [0., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'a', 'b', 'c']}
        )
        rkms = calc_rkm(dataset, descriptor='conds')
        assert_allclose(rkms.get_matrices()[0], [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])

    def test_sorts_conditions(self):
        """The rows and columns follow the sorted condition labels, as in calc_rdm

        The dataset lists c before a and b; the kernel matrix is in the order
        a, b, c.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        dataset = Dataset(
            np.array([[0., 2.], [1., 0.], [1., 1.]]),
            obs_descriptors={'conds': ['c', 'a', 'b']}
        )
        rkms = calc_rkm(dataset, descriptor='conds')
        assert_array_equal(rkms.pattern_descriptors['conds'], ['a', 'b', 'c'])
        assert_allclose(rkms.get_matrices()[0], [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])

    def test_labels_and_parameters(self):
        """The result is labelled with the kernel measure and records its parameters"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        from rsatoolbox.rdm.measures import InnerProduct
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rkms = calc_rkm(dataset, method=InnerProduct(remove_mean=True), descriptor='conds')
        self.assertEqual(rkms.kernel_measure, 'inner product')
        self.assertEqual(rkms.descriptors['remove_mean'], True)

    def test_method_by_name(self):
        """Naming the method gives the measure with its default parameters"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        from rsatoolbox.rdm.measures import InnerProduct
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        self.assertEqual(
            calc_rkm(dataset, method='inner_product', descriptor='conds'),
            calc_rkm(dataset, method=InnerProduct(), descriptor='conds')
        )

    def test_unknown_method(self):
        """An unknown method name is an error"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        dataset = Dataset(np.array([[1., 0.], [1., 1.], [0., 2.]]))
        with self.assertRaisesRegex(ValueError, 'Unknown kernel method'):
            calc_rkm(dataset, method='euclidean')
