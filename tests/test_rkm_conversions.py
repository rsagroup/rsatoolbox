"""Tests for the conversions between kernel matrices (RKMs) and RDMs

Most examples use three patterns a = (1, 0), b = (1, 1) and c = (0, 2), with
the kernel matrix of their inner products, the squared norms on the diagonal:

    1  1  0
    1  2  2
    0  2  4
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestRKMConversions(TestCase):

    def test_to_rdms(self):
        """The kernel matrix gives the squared Euclidean distances between the patterns

        The squared distance between two patterns expands into inner products,
        |a - b|^2 = a.a + b.b - 2 a.b, and the kernel matrix holds all of them:
        the squared norms on its diagonal, the other inner products off it.
        For a, b and c that gives a squared distance of 1 between a and b, 5
        between a and c, and 2 between b and c.
        """
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(
            np.array([[1, 1, 0, 2, 2, 4]]),
            pattern_descriptors={'conds': ['a', 'b', 'c']}
        )
        rdms = rkms.to_rdms()
        self.assertEqual(rdms.dissimilarity_measure, 'squared euclidean')
        assert_allclose(rdms.get_vectors(), [[1, 5, 2]])
        assert_array_equal(rdms.pattern_descriptors['conds'], ['a', 'b', 'c'])

    def test_to_rkms(self):
        """Framed RDMs give the kernel matrix, on the scale of the distances

        The distance of each pattern to the all-zero pattern is its squared
        norm, so k_ij = (d_i0 + d_j0 - d_ij) / 2. calc_rdm's Euclidean distances
        are divided by the number of channels, 2 here, so the kernel matrix is
        half the inner products. The all-zero pattern is left out.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        framed = dataset.frame('conds', all_c_scale=None)
        rkms = calc_rdm(framed, descriptor='conds').to_rkms()
        assert_array_equal(rkms.pattern_descriptors['conds'], ['a', 'b', 'c'])
        assert_allclose(rkms.get_matrices()[0], np.array([
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ]) / 2)

    def test_to_rkms_and_back(self):
        """Converting framed RDMs to kernel matrices and back gives the same distances

        Only the all-zero pattern is lost, so the distances between the other
        patterns, including the all-c pattern, come back unchanged.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        dataset = Dataset(
            np.random.default_rng(0).random((4, 3)),
            obs_descriptors={'conds': [1, 2, 3, 4]}
        )
        rdms = calc_rdm(dataset.frame('conds'), descriptor='conds')
        without_zero = rdms.subset_pattern('framing', ['original', 'all_c'])
        assert_allclose(rdms.to_rkms().to_rdms().get_vectors(), without_zero.get_vectors())

    def test_round_trip_keeps_the_measure(self):
        """Distances given back by kernels made from RDMs keep their original label

        Kernel matrices made from Mahalanobis distances give back Mahalanobis
        distances, not Euclidean ones, so the RDMs are labelled as before.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        dataset = Dataset(
            np.random.default_rng(0).random((4, 3)),
            obs_descriptors={'conds': [1, 2, 3, 4]}
        )
        rdms = calc_rdm(dataset.frame('conds'), descriptor='conds', method='mahalanobis')
        round_trip = rdms.to_rkms().to_rdms()
        self.assertEqual(round_trip.dissimilarity_measure, rdms.dissimilarity_measure)
        self.assertEqual(round_trip.descriptors, rdms.descriptors)

    def test_to_rkms_needs_framing(self):
        """Without the all-zero pattern, the kernel matrix can't be recovered"""
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(np.array([[1., 5., 2.]]), dissimilarity_measure='squared euclidean')
        with self.assertRaisesRegex(ValueError, 'framing'):
            rdms.to_rkms()

    def test_to_rkms_needs_squared_distances(self):
        """Kernel matrices only follow from squared distances, not e.g. correlation distances"""
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(
            np.array([[1., 5., 2.]]),
            dissimilarity_measure='correlation',
            pattern_descriptors={'framing': ['original', 'original', 'all_z']}
        )
        with self.assertRaisesRegex(ValueError, 'squared distances'):
            rdms.to_rkms()
