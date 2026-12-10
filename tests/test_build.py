"""Tests for the descriptors of RDMs built from a dataset"""
from unittest import TestCase
import warnings
import numpy as np


class TestBuildRdms(TestCase):

    def test_integer_descriptor_varying_within_condition(self):
        """An integer obs descriptor that varies within a condition, such as the run,
        is left out of the pattern descriptors, without a warning"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        ds = Dataset(
            np.random.default_rng(0).random((6, 2)),
            obs_descriptors={'stim': [0, 1, 2] * 2, 'run': [0] * 3 + [1] * 3})
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            rdm = calc_rdm(ds, descriptor='stim')
        self.assertNotIn('run', rdm.pattern_descriptors)
