"""Unit tests for rescaling and averaging partial RDMs
"""
# pylint: disable=import-outside-toplevel, no-self-use
from unittest import TestCase
from numpy import array, nan, isnan, mean, abs as _abs, diff, allclose, vstack
from numpy.testing import assert_almost_equal, assert_array_equal
from scipy.stats import pearsonr


def non_nan(vectors, row=0):
    """Select only non-nan values from the first row"""
    return vectors[row, ~isnan(vectors[row, :])]


class RdmsCombineTests(TestCase):
    """Unit tests for rescaling and averaging partial RDMs
    """

    def test_rescale(self):
        """The rescale function bring the RDMs as close together as possible
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial = array([
            [  1,   2, nan,   3, nan, nan],
            [nan, nan, nan,   4,   5,   6],
        ])
        partial_rdms = RDMs(
            dissimilarities=partial
        )
        rescaled_rdms = rescale(partial_rdms)
        rescaled = rescaled_rdms.dissimilarities
        assert_almost_equal(rescaled[0, 3], rescaled[1, 3], decimal=4)
        assert_almost_equal(
            pearsonr(non_nan(partial), non_nan(rescaled))[0],
            1,
            decimal=7
        )
        actual_rescaled = array([
            [0.1438, 0.2877, nan, 0.4315,    nan,    nan],
            [   nan,    nan, nan, 0.4316, 0.5395, 0.6474]
        ])
        assert_almost_equal(rescaled, actual_rescaled, decimal=4)
        assert_array_equal(
            rescaled_rdms.rdm_descriptors.get('rescalingWeights'),
            array([
                [  1,   4, nan,    9,  nan,  nan],
                [nan, nan, nan,   16,   25,   36],
            ])
        )

    def test_rescale_setsize(self):
        """The rescale function bring the RDMs as close together as possible
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [nan, nan, nan,   4,   5, nan],
            ])
        )
        rescaled_rdms = rescale(partial_rdms, method='setsize')
        assert_almost_equal(
            rescaled_rdms.rdm_descriptors.get('rescalingWeights'),
            array([
                [0.3333, 0.3333, nan, 0.3333,  nan,  nan],
                [   nan,    nan, nan,    0.5,   0.5, nan],
            ]),
            decimal=4
        )

    def test_rescale_threshold(self):
        """The rescale function bring the RDMs as close together as possible
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [nan, nan, nan,   4,   5, nan],
            ])
        )
        ## high threshold, fewer iterations, substantial difference remaining
        rescaled_rdms = rescale(partial_rdms, method='simple', threshold=10)
        common_pair = rescaled_rdms.dissimilarities[:, 3]
        rel_diff = _abs(diff(common_pair)/mean(common_pair))
        self.assertGreater(rel_diff[0], 0.1)
        ## low threshold, more iterations, difference small
        rescaled_rdms = rescale(partial_rdms, method='simple', threshold=0.00001)
        common_pair = rescaled_rdms.dissimilarities[:, 3]
        rel_diff = _abs(diff(common_pair)/mean(common_pair))
        self.assertLess(rel_diff[0], 0.01)

    def test_rescale_min_distance(self):
        """Distances in radii with min_distance 0.4 give the same result
        as distances in diameters with the default of 0.2
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        diameters = array([
            [0.1, 0.5, nan, 0.9, nan, nan],
            [nan, nan, nan, 0.8, 0.15, 1.0],
        ])
        in_diameters = rescale(RDMs(dissimilarities=diameters))
        in_radii = rescale(RDMs(dissimilarities=diameters * 2),
                           min_distance=0.4)
        assert_almost_equal(in_radii.dissimilarities,
                            in_diameters.dissimilarities)
        assert_almost_equal(
            in_radii.rdm_descriptors['rescalingWeights'],
            in_diameters.rdm_descriptors['rescalingWeights'] * 4
        )
        ## without adjusting min_distance, the floor applies differently
        unadjusted = rescale(RDMs(dissimilarities=diameters * 2))
        self.assertFalse(allclose(
            unadjusted.rdm_descriptors['rescalingWeights'],
            in_diameters.rdm_descriptors['rescalingWeights'] * 4,
            equal_nan=True
        ))

    def test_rescale_max_iter(self):
        """rescale stops after max_iter iterations and warns that it
        did not converge
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [nan, nan, nan,   4,   5, nan],
            ])
        )
        with self.assertWarnsRegex(UserWarning, 'without converging'):
            rescaled_rdms = rescale(partial_rdms, method='simple', max_iter=1)
        common_pair = rescaled_rdms.dissimilarities[:, 3]
        rel_diff = _abs(diff(common_pair)/mean(common_pair))
        self.assertGreater(rel_diff[0], 0.1)

    def test_rescale_converges_without_warning(self):
        """With the default max_iter, rescale converges and does not warn
        """
        import warnings
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [nan, nan, nan,   4,   5, nan],
            ])
        )
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            rescale(partial_rdms, method='simple')

    def test_mean_no_weights(self):
        """RDMs.mean() returns an RDMs with the nan omitted mean of the rdms
        """
        from rsatoolbox.rdm.rdms import RDMs
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [  2,   1, nan,   4,   5,   6],
            ])
        )
        assert_almost_equal(
            partial_rdms.mean().dissimilarities,
            array([[ 1.5,  1.5, nan, 3.5, 5, 6]])
        )

    def test_weighted_mean(self):
        """Weights passed or stored in a descriptor are used in average
        """
        from rsatoolbox.rdm.rdms import RDMs
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [  2,   1, nan,   4,   5,   6],
            ]),
            descriptors={'subj': 1}
        )
        weights = array([
            [  1,   1, nan,   1, nan, nan],
            [  2,   2, nan,   2,   2,   2],
        ])
        assert_almost_equal(
            partial_rdms.mean(weights=weights).dissimilarities,
            array([[1.6667, 1.3333, nan, 3.6667, 5.0000, 6.0000]]),
            decimal=3
        )
        partial_rdms.rdm_descriptors['theWeights'] = weights
        mean_rdm = partial_rdms.mean(weights='theWeights')
        assert_almost_equal(
            mean_rdm.dissimilarities,
            array([[1.6667, 1.3333, nan, 3.6667, 5.0000, 6.0000]]),
            decimal=3
        )
        self.assertEqual(mean_rdm.descriptors, {'subj': 1})

    def test_weighted_mean_ignores_weights_of_missing_values(self):
        """Weights where the dissimilarity is missing do not count
        """
        from rsatoolbox.rdm.rdms import RDMs
        partial_rdms = RDMs(
            dissimilarities=array([
                [  1,   2, nan,   3, nan, nan],
                [  2,   1, nan,   4,   5,   6],
            ])
        )
        weights = array([
            [  1,   1,   1,   1,   1,   1],
            [  2,   2,   2,   2,   2,   2],
        ])
        assert_almost_equal(
            partial_rdms.mean(weights=weights).dissimilarities,
            array([[1.6667, 1.3333, nan, 3.6667, 5.0000, 6.0000]]),
            decimal=3
        )

    def test_rescale_ignores_all_zero_rdm(self):
        """An RDM with all dissimilarities zero can not be scaled; it
        does not change the average of the others
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import rescale
        partial = array([
            [  1,   2, nan,   3, nan, nan],
            [nan, nan, nan,   4,   5,   6],
        ])
        zeros = array([[0, 0, nan, 0, nan, nan]])
        for method in ('evidence', 'setsize', 'simple'):
            expected = rescale(RDMs(partial), method=method,
                               threshold=1e-20).mean(
                weights='rescalingWeights')
            actual = rescale(RDMs(vstack([partial, zeros])), method=method,
                             threshold=1e-20).mean(
                weights='rescalingWeights')
            assert_almost_equal(actual.dissimilarities,
                                expected.dissimilarities)

    def test_from_partials_based_on_list_of_rdms_objects(self):
        """In this case the complete list of conditions is determined
        from the RDMs passed.
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import from_partials
        rdms1 = RDMs(
            dissimilarities=array([[1, 2, 3]]),
            dissimilarity_measure='shared_measure',
            descriptors=dict(shared_desc='shared_val', diff_desc='one'),
            rdm_descriptors=dict(rdesc=['foo1']),
            pattern_descriptors=dict(conds=['a', 'b', 'c']),
        )
        rdms23 = RDMs(
            dissimilarities=array([[4, 5, 6], [7, 8, 9]]),
            dissimilarity_measure='shared_measure',
            descriptors=dict(shared_desc='shared_val', diff_desc='two-three'),
            rdm_descriptors=dict(rdesc=['foo2', 'foo3']),
            pattern_descriptors=dict(conds=['b', 'c', 'd']),
        )
        rdms = from_partials([rdms1, rdms23])
        self.assertEqual(rdms.n_rdm, 3)
        self.assertEqual(rdms.n_cond, 4)
        self.assertEqual(rdms.dissimilarity_measure, 'shared_measure')
        self.assertEqual(rdms.descriptors.get('shared_desc'), 'shared_val')
        assert_array_equal(
            rdms.rdm_descriptors.get('diff_desc'),
            ['one', 'two-three', 'two-three']
        )
        assert_array_equal(
            rdms.rdm_descriptors.get('rdesc'),
            ['foo1', 'foo2', 'foo3']
        )
        assert_array_equal(
            rdms.pattern_descriptors.get('conds'),
            ['a', 'b', 'c', 'd']
        )
        assert_array_equal(
            rdms.dissimilarities,
            array([
                [  1,   2, nan,   3, nan, nan],
                [nan, nan, nan,   4,   5,   6],
                [nan, nan, nan,   7,   8,   9]
            ])
        )

    def test_from_partials_with_list_of_pattern_descriptors(self):
        """Where the user explicitly chooses the patterns

        We pass a list with a single RDMs object containing one RDM,
        then specify one additional pattern not covered in the RDM.
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import from_partials
        rdms1 = RDMs(
            dissimilarities=array([[1, 2, 3]]),
            dissimilarity_measure='measure',
            pattern_descriptors=dict(conds=['b', 'c', 'd']),
        )
        rdms = from_partials([rdms1], all_patterns=['a', 'b', 'c', 'd'])
        self.assertEqual(rdms.n_rdm, 1)
        self.assertEqual(rdms.n_cond, 4)
        assert_array_equal(
            rdms.pattern_descriptors.get('conds'),
            ['a', 'b', 'c', 'd']
        )
        assert_array_equal(
            rdms.dissimilarities,
            array([
                [nan, nan, nan,   1,   2,   3],
            ])
        )

    def test_from_partials_keeps_other_pattern_descriptors(self):
        """Other pattern descriptors are carried over, pattern by pattern

        category has one value per condition across both RDMs, so it is kept.
        session has different values for the shared conditions b and c, so it is
        dropped, as calc_rdm drops descriptors that vary within a condition.
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.rdm.combine import from_partials
        rdms1 = RDMs(
            dissimilarities=array([[1, 2, 3]]),
            pattern_descriptors=dict(
                conds=['a', 'b', 'c'],
                category=['x', 'x', 'y'],
                session=[1, 1, 1],
            ),
        )
        rdms2 = RDMs(
            dissimilarities=array([[4, 5, 6]]),
            pattern_descriptors=dict(
                conds=['b', 'c', 'd'],
                category=['x', 'y', 'y'],
                session=[2, 2, 2],
            ),
        )
        rdms = from_partials([rdms1, rdms2])
        assert_array_equal(rdms.pattern_descriptors['category'], ['x', 'x', 'y', 'y'])
        self.assertNotIn('session', rdms.pattern_descriptors)
