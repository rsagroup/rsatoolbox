"""Tests for the mean and norm profiles of the conditions

The examples use three conditions with two channels and one observation each,
a = (1, 0), b = (1, 1) and c = (0, 2), so the expected values can be checked
by hand.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestProfiles(TestCase):

    def test_mean_profile(self):
        """The mean of each condition pattern across channels: 1/2, 1 and 1"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm_mean_profile
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        profile = calc_rdm_mean_profile(dataset, descriptor='conds')
        assert_allclose(profile, [1 / 2, 1, 1])

    def test_norm_profile(self):
        """The length (L2 norm) of each condition pattern: 1, sqrt(2) and 2"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm_norm_profile
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        profile = calc_rdm_norm_profile(dataset, descriptor='conds')
        assert_allclose(profile, [1, np.sqrt(2), 2])
