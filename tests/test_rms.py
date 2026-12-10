"""Tests for RMs, the base class that RDMs and kernel matrices (RKMs) share

RMs holds what both kinds of matrices do the same way. The two differ in
whether their vectors include the diagonal: an RDM vector of three patterns
has 3 entries, a kernel vector 6.
"""
from unittest import TestCase
from re import escape
import pickle
import numpy as np
from numpy.testing import assert_array_equal


class TestRMs(TestCase):

    def test_not_created_directly(self):
        """RMs itself can't be created: only RDMs and RKMs say how to read a vector

        A vector of 6 entries is an RDM of 4 patterns or a kernel matrix of 3.
        """
        from rsatoolbox.rdm.rms import RMs
        with self.assertRaises(TypeError):
            RMs(np.zeros((1, 6)))  # type: ignore[abstract]

    def test_methods_return_the_same_kind(self):
        """Selecting, averaging and copying give back RDMs from RDMs and RKMs from RKMs"""
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.rkms import RKMs
        for rms in [RDMs(np.ones((2, 3))), RKMs(np.ones((2, 6)))]:
            kind = type(rms)
            self.assertIs(type(rms[0]), kind)
            self.assertIs(type(rms.subset('index', 0)), kind)
            self.assertIs(type(rms.subset_pattern('index', [0, 1])), kind)
            self.assertIs(type(rms.subsample_pattern('index', [0, 0])), kind)
            self.assertIs(type(rms.mean()), kind)
            self.assertIs(type(rms.copy()), kind)

    def test_rdm_vector_length(self):
        """An RDM vector must have the length of an upper triangle without its diagonal

        For n patterns that is n * (n - 1) / 2: 1, 3, 6, 10 and so on. A
        vector of length 4 fits no number of patterns, so it is refused when
        the RDMs are created rather than when they are first used.
        """
        from rsatoolbox.rdm.rdms import RDMs
        with self.assertRaisesRegex(ValueError, escape('n * (n - 1) / 2')):
            RDMs(np.zeros((1, 4)))

    def test_pickles_keep_working(self):
        """Pickled RDMs load, also when pickled before RMs, under the RDMs names

        RDMs pickled before then stored their dissimilarities, number of RDMs,
        RDM descriptors and dissimilarity measure under those names.
        """
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(np.array([[1., 5., 2.]]), dissimilarity_measure='euclidean')
        self.assertEqual(pickle.loads(pickle.dumps(rdms)), rdms)
        old = RDMs.__new__(RDMs)
        old.__setstate__({
            'dissimilarities': np.array([[1., 5., 2.]]),
            'n_rdm': 1,
            'n_cond': 3,
            'descriptors': {},
            'rdm_descriptors': {'index': [0]},
            'pattern_descriptors': {'index': [0, 1, 2]},
            'dissimilarity_measure': 'euclidean',
        })
        assert_array_equal(old.get_vectors(), [[1, 5, 2]])
        self.assertEqual(old.n_rdm, 1)
        self.assertEqual(old.dissimilarity_measure, 'euclidean')
        self.assertEqual(old, rdms)
