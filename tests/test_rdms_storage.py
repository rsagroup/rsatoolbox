"""Tests for how RDMs store their dissimilarities: which entry belongs to which
pair of patterns, the keys they are saved under, and assigning to their attributes

The examples number the patterns' dissimilarities so that each pair can be told
apart. For four patterns a, b, c and d, an RDM vector lists the pairs row by row
from the upper triangle: ab, ac, ad, bc, bd, cd.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_equal


class TestRDMsStorage(TestCase):

    def test_subset_pattern_keeps_the_pairs_of_the_patterns(self):
        """Keeping some patterns keeps exactly the dissimilarities between them

        With the pairs ab, ac, ad, bc, bd and cd numbered 1 to 6, keeping a, c
        and d keeps the pairs ac, ad and cd: 2, 3 and 6.
        """
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(
            np.array([[1., 2., 3., 4., 5., 6.]]),
            pattern_descriptors={'conds': ['a', 'b', 'c', 'd']}
        )
        subset = rdms.subset_pattern('conds', ['a', 'c', 'd'])
        assert_array_equal(subset.get_vectors(), [[2, 3, 6]])

    def test_subsample_pattern_marks_copies(self):
        """Repeated patterns are copied, with NaN between two copies of a pattern

        With the pairs ab, ac, ad, bc, bd and cd numbered 1 to 6, sampling a
        twice and c once gives the patterns a, a, c. The dissimilarity between
        the two copies of a would be a trivial zero, so it is NaN; both copies
        of a are 2 from c.
        """
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(
            np.array([[1., 2., 3., 4., 5., 6.]]),
            pattern_descriptors={'conds': ['a', 'b', 'c', 'd']}
        )
        sample = rdms.subsample_pattern('conds', ['a', 'a', 'c'])
        assert_array_equal(sample.get_vectors(), [[np.nan, 2, 2]])
        assert_array_equal(sample.pattern_descriptors['conds'], ['a', 'a', 'c'])

    def test_loads_the_stored_keys(self):
        """RDMs are saved under fixed keys, so files from other versions load

        A dictionary with the keys RDMs are saved under loads into the same
        RDMs, and converting those RDMs back gives the same keys.
        """
        from rsatoolbox.rdm.rdms import RDMs, rdms_from_dict
        stored = {
            'dissimilarities': np.array([[1., 2., 3., 4., 5., 6.]]),
            'descriptors': {'subject': 1},
            'rdm_descriptors': {'session': [3], 'index': [0]},
            'pattern_descriptors': {'conds': ['a', 'b', 'c', 'd'], 'index': [0, 1, 2, 3]},
            'dissimilarity_measure': 'squared euclidean',
        }
        rdms = rdms_from_dict(stored)
        self.assertIsInstance(rdms, RDMs)
        assert_array_equal(rdms.get_vectors(), [[1, 2, 3, 4, 5, 6]])
        self.assertEqual(rdms.dissimilarity_measure, 'squared euclidean')
        self.assertEqual(rdms.descriptors, {'subject': 1})
        assert_array_equal(rdms.rdm_descriptors['session'], [3])
        assert_array_equal(rdms.pattern_descriptors['conds'], ['a', 'b', 'c', 'd'])
        self.assertEqual(set(rdms.to_dict()), set(stored))

    def test_assigned_dissimilarities_measure_and_descriptors_are_used(self):
        """Assigned dissimilarities, measure and RDM descriptors replace the originals

        Code that computes RDMs sets the dissimilarity measure after creating
        them, and users may assign new dissimilarities or RDM descriptors. A
        copy of the RDMs then has the assigned measure and dissimilarities, and
        selecting by the assigned session descriptor gives the assigned
        dissimilarities of that session.
        """
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(np.array([[1., 2., 3.], [4., 5., 6.]]))
        rdms.dissimilarity_measure = 'squared euclidean'
        rdms.dissimilarities = np.array([[7., 8., 9.], [1., 1., 1.]])
        rdms.rdm_descriptors = {'session': [1, 2], 'index': [0, 1]}
        copy = rdms.copy()
        self.assertEqual(copy.dissimilarity_measure, 'squared euclidean')
        assert_array_equal(copy.get_vectors(), [[7, 8, 9], [1, 1, 1]])
        assert_array_equal(rdms.subset('session', 1).get_vectors(), [[7, 8, 9]])
