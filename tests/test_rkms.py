"""Tests for RKMs, the representational kernel matrices

Most examples use the kernel matrix of three patterns a = (1, 0), b = (1, 1)
and c = (0, 2): their inner products, with the squared norms on the diagonal.

    1  1  0
    1  2  2
    0  2  4
"""
from io import BytesIO
from re import escape
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestRKMs(TestCase):

    def test_vectors_include_the_diagonal(self):
        """Each kernel matrix is stored as its upper triangle, including the diagonal

        Row by row: k_aa, k_ab, k_ac, then k_bb, k_bc, then k_cc.
        """
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(np.array([[
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ]]))
        assert_array_equal(rkms.get_vectors(), [[1, 1, 0, 2, 2, 4]])
        self.assertEqual(rkms.n_cond, 3)
        assert_array_equal(rkms.get_matrices()[0], [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])

    def test_vector_length(self):
        """A vector must have the length of an upper triangle with its diagonal

        For n conditions that is n * (n + 1) / 2: 1, 3, 6, 10 and so on. A
        vector of length 4 doesn't fit any number of conditions.
        """
        from rsatoolbox.rdm.rkms import RKMs
        with self.assertRaisesRegex(ValueError, escape('n * (n + 1) / 2')):
            RKMs(np.zeros((1, 4)))

    def test_subset_pattern(self):
        """Keeping patterns a and c keeps their rows and columns, diagonal included"""
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(
            np.array([[1, 1, 0, 2, 2, 4]]),
            pattern_descriptors={'conds': ['a', 'b', 'c']}
        )
        subset = rkms.subset_pattern('conds', ['a', 'c'])
        assert_array_equal(subset.get_matrices()[0], [
            [1, 0],
            [0, 4],
        ])
        assert_array_equal(subset.pattern_descriptors['conds'], ['a', 'c'])

    def test_subsample_pattern_duplicates(self):
        """Repeated patterns are copied, with NaN between two copies of a pattern

        Sampling a twice and b once: the entry between the two copies of a
        would repeat a's squared norm, which is trivial to predict, so it is
        NaN. The diagonal keeps the squared norms.
        """
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(
            np.array([[1, 1, 0, 2, 2, 4]]),
            pattern_descriptors={'conds': ['a', 'b', 'c']}
        )
        sample = rkms.subsample_pattern('conds', ['a', 'a', 'b'])
        assert_array_equal(sample.get_matrices()[0], [
            [1, np.nan, 1],
            [np.nan, 1, 1],
            [1, 1, 2],
        ])

    def test_sort_by(self):
        """Sorting the patterns moves their rows and columns, diagonal included

        The kernel matrix lists c, a, b; sorted, it is in the order a, b, c.
        """
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(
            np.array([[
                [4, 0, 2],
                [0, 1, 1],
                [2, 1, 2],
            ]]),
            pattern_descriptors={'conds': ['c', 'a', 'b']}
        )
        rkms.sort_by(conds='alpha')
        assert_array_equal(rkms.get_matrices()[0], [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])
        assert_array_equal(rkms.pattern_descriptors['conds'], ['a', 'b', 'c'])

    def test_subset_and_mean(self):
        """Kernel matrices are selected by their descriptors, and averaged entry by entry"""
        from rsatoolbox.rdm.rkms import RKMs
        rkms = RKMs(
            np.array([[1, 1, 0, 2, 2, 4], [3, 1, 2, 2, 0, 0], [0, 0, 0, 0, 0, 0]]),
            rkm_descriptors={'subject': [1, 2, 3]}
        )
        subset = rkms.subset('subject', [1, 2])
        assert_array_equal(subset.rkm_descriptors['subject'], [1, 2])
        assert_allclose(subset.mean().get_vectors(), [[2, 1, 1, 2, 1, 2]])

    def test_save_load(self):
        """Saving and loading gives the same RKMs, in hdf5 and pickle files"""
        from rsatoolbox.rdm.rkms import RKMs, load_rkm
        rkms = RKMs(
            np.array([[1., 1., 0., 2., 2., 4.]]),
            kernel_measure='inner product',
            descriptors={'subject': 1},
            rkm_descriptors={'session': [3]},
            pattern_descriptors={'conds': ['a', 'b', 'c']}
        )
        for file_type in ['hdf5', 'pkl']:
            file = BytesIO()
            rkms.save(file, file_type=file_type)
            file.seek(0)
            loaded = load_rkm(file, file_type=file_type)
            assert_array_equal(loaded.get_vectors(), rkms.get_vectors(), err_msg=file_type)
            self.assertEqual(loaded.kernel_measure, 'inner product')
            self.assertEqual(loaded.descriptors['subject'], 1)
            assert_array_equal(loaded.rkm_descriptors['session'], [3])
            assert_array_equal(loaded.pattern_descriptors['conds'], ['a', 'b', 'c'])

