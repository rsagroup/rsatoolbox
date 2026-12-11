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

    def test_index_preserved_without_descriptor(self):
        """calc_rdm and calc_rkm keep the default 'index' pattern descriptor
        when called without a descriptor, so downstream functions using
        'index' by default work."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.inference import bootstrap_sample_pattern
        from rsatoolbox.rdm.calc import calc_rdm, calc_rkm

        rng = np.random.default_rng(0)
        ds = Dataset(rng.random((4, 3)), obs_descriptors={'cond': ['a', 'b', 'c', 'd']})
        rdm = calc_rdm(ds)
        self.assertEqual(list(rdm.pattern_descriptors['index']), [0, 1, 2, 3])
        self.assertEqual(list(rdm.pattern_descriptors['cond']), ['a', 'b', 'c', 'd'])
        sample, _ = bootstrap_sample_pattern(rdm)
        self.assertEqual(sample.n_cond, 4)

        ds_no_desc = Dataset(rng.random((4, 3)))
        rdm_no_desc = calc_rdm(ds_no_desc)
        self.assertEqual(list(rdm_no_desc.pattern_descriptors['index']), [0, 1, 2, 3])

        rkm = calc_rkm(ds)
        self.assertEqual(list(rkm.pattern_descriptors['index']), [0, 1, 2, 3])
        self.assertEqual(list(rkm.pattern_descriptors['cond']), ['a', 'b', 'c', 'd'])

    def test_custom_index_obs_descriptor_copied_without_descriptor(self):
        """An explicit 'index' obs descriptor on the dataset overrides the
        default pattern index and is copied rather than aliased."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm

        index_vals = [10, 20, 30, 40]
        ds = Dataset(
            np.random.default_rng(0).random((4, 3)),
            obs_descriptors={'index': index_vals})
        rdm = calc_rdm(ds)
        index_vals[0] = 999
        self.assertEqual(list(rdm.pattern_descriptors['index']), [10, 20, 30, 40])
