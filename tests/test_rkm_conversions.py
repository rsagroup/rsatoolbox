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
        """The squared distances follow from the kernel: d_ij = k_ii + k_jj - 2 k_ij

        d_ab = 1 + 2 - 2 = 1, d_ac = 1 + 4 - 0 = 5 and d_bc = 2 + 4 - 4 = 2,
        the squared lengths of a - b = (0, -1), a - c = (1, -2) and
        b - c = (1, -1).
        """
        from rsatoolbox.rdm import RKMs
        rkms = RKMs(
            np.array([[1, 1, 0, 2, 2, 4]]),
            pattern_descriptors={'conds': ['a', 'b', 'c']}
        )
        rdms = rkms.to_rdms()
        assert_allclose(rdms.get_vectors(), [[1, 5, 2]])
        assert_array_equal(rdms.pattern_descriptors['conds'], ['a', 'b', 'c'])

    def test_to_rkms(self):
        """Framed RDMs give the kernel matrix, on the scale of the distances

        The distance of each pattern to the all-zero pattern is its squared
        norm, so k_ij = (d_i0 + d_j0 - d_ij) / 2. calc_rdm's Euclidean distances
        are divided by the number of channels, 2 here, so the kernel matrix is
        half the inner products. The all-zero pattern is left out.
        """
        from rsatoolbox.data import Dataset
        from rsatoolbox.rdm import calc_rdm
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
        from rsatoolbox.data import Dataset
        from rsatoolbox.rdm import calc_rdm
        dataset = Dataset(
            np.random.default_rng(0).random((4, 3)),
            obs_descriptors={'conds': [1, 2, 3, 4]}
        )
        rdms = calc_rdm(dataset.frame('conds'), descriptor='conds')
        without_zero = rdms.subset_pattern('framing', ['original', 'all_c'])
        assert_allclose(rdms.to_rkms().to_rdms().get_vectors(), without_zero.get_vectors())

    def test_to_rkms_needs_framing(self):
        """Without the all-zero pattern, the kernel matrix can't be recovered"""
        from rsatoolbox.rdm import RDMs
        rdms = RDMs(np.array([[1., 5., 2.]]), dissimilarity_measure='squared euclidean')
        with self.assertRaisesRegex(ValueError, 'framing'):
            rdms.to_rkms()

    def test_to_rkms_needs_squared_distances(self):
        """Kernel matrices only follow from squared distances, not e.g. correlation distances"""
        from rsatoolbox.rdm import RDMs
        rdms = RDMs(
            np.array([[1., 5., 2.]]),
            dissimilarity_measure='correlation',
            pattern_descriptors={'framing': ['original', 'original', 'all_z']}
        )
        with self.assertRaisesRegex(ValueError, 'squared distances'):
            rdms.to_rkms()
