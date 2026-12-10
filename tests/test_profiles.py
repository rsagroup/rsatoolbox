"""Tests for the mean and norm profiles of the conditions

The examples use three conditions with two channels and one observation each,
a = (1, 0), b = (1, 1) and c = (0, 2), so the expected values can be checked
by hand.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestProfiles(TestCase):

    def test_mean_profile(self):
        """The mean of each condition pattern across channels: 1/2, 1 and 1"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.profiles import calc_mean_profile
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        profile, conditions = calc_mean_profile(dataset, descriptor='conds')
        assert_allclose(profile, [1 / 2, 1, 1])
        assert_array_equal(conditions, ['a', 'b', 'c'])

    def test_norm_profile(self):
        """The length (L2 norm) of each condition pattern: 1, sqrt(2) and 2"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.profiles import calc_norm_profile
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        profile, conditions = calc_norm_profile(dataset, descriptor='conds')
        assert_allclose(profile, [1, np.sqrt(2), 2])
        assert_array_equal(conditions, ['a', 'b', 'c'])

    def test_conditions_sorted_like_calc_rdm(self):
        """With the conditions out of order in the dataset, the profile is sorted
        like the RDM's patterns, so its values line up with the RDM's rows

        The rows are c, a, b; the profile and the RDM both come out as a, b, c.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.profiles import calc_mean_profile
        dataset = Dataset(
            np.array([[0., 2.], [1., 0.], [1., 1.]]),
            obs_descriptors={'conds': ['c', 'a', 'b']}
        )
        profile, conditions = calc_mean_profile(dataset, descriptor='conds')
        assert_allclose(profile, [1 / 2, 1, 1])
        assert_array_equal(conditions, ['a', 'b', 'c'])
        rdm = calc_rdm(dataset, descriptor='conds')
        assert_array_equal(conditions, rdm.pattern_descriptors['conds'])

    def test_averages_observations_per_condition(self):
        """Observations of the same condition are averaged before the profile

        Two observations of a, (1, 0) and (1, 2), average to (1, 1), whose
        length is sqrt(2); b = (0, 3) has length 3.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.profiles import calc_norm_profile
        dataset = Dataset(
            np.array([[1., 0.], [0., 3.], [1., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'a']}
        )
        profile, conditions = calc_norm_profile(dataset, descriptor='conds')
        assert_allclose(profile, [np.sqrt(2), 3])
        assert_array_equal(conditions, ['a', 'b'])
