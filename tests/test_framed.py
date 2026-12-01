"""
Tests for Framed RSA
"""
import unittest
import rsatoolbox.data as rsd
import numpy as np


class TestFramedDataset(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.n_stim = 10
        self.n_channel = 20
        self.n_fold = 5
        self.n_trials = self.n_stim * self.n_fold
        self.patterns_orig = self.rng.random((self.n_trials, self.n_channel))
        stim = np.repeat(np.arange(self.n_stim), self.n_fold)
        folds = np.tile(np.arange(self.n_fold), self.n_stim)
        self.dataset_basic = rsd.FramedDataset(measurements=self.patterns_orig,
                                               obs_descriptors={'stim': stim,
                                                                'fold': folds},
                                               cond_descriptor='stim',
                                               include_all_zeros=False,
                                               all_c_scale=None)
        self.dataset_zeros = rsd.FramedDataset(measurements=self.patterns_orig,
                                               obs_descriptors={'stim': stim,
                                                                'fold': folds},
                                               cond_descriptor='stim',
                                               include_all_zeros=True,
                                               all_c_scale=None)
        self.dataset_full = rsd.FramedDataset(measurements=self.patterns_orig,
                                              obs_descriptors={'stim': stim,
                                                               'fold': folds},
                                              cond_descriptor='stim',
                                              include_all_zeros=True,
                                              all_c_scale=1)

    def test_basic_shape(self):
        assert self.dataset_basic.measurements.shape[0] == self.n_trials

    def test_zeros_shape(self):
        assert self.dataset_zeros.measurements.shape[0] == self.n_trials + self.n_fold

    def test_full_shape(self):
        assert self.dataset_full.measurements.shape[0] == self.n_trials + self.n_fold * 2

    def test_sigmak(self):
        sigma_k_fromdata = self.dataset_full.get_sigmak(from_data=True, cv_desc='fold')
        sigma_k_notdata = self.dataset_full.get_sigmak(from_data=False, cv_desc='fold')
        assert sigma_k_fromdata.shape == (self.n_stim + 2, self.n_stim + 2)
        assert sigma_k_notdata.shape == (self.n_stim + 2, self.n_stim + 2)
        assert sigma_k_fromdata[0, 0] == 0
        assert sigma_k_fromdata[-1, -1] == 0
        assert sigma_k_notdata[0, 0] == 0
        assert sigma_k_notdata[-1, -1] == 0
        assert sigma_k_notdata[1, 1] == 1

    def test_mask(self):
        mask = self.dataset_full.get_framed_rdm_mask()
        assert mask.shape == (self.n_stim + 2, self.n_stim + 2)
        # rows and columns of the two framing patterns: (n+2)^2 - n^2 entries
        assert mask.sum() == 4 * (self.n_stim + 2) - 4
        assert mask[0, 0] == 1
        assert mask[-1, -1] == 1
        assert mask[1, 1] == 0

    def test_framing_labels_and_order(self):
        stim = self.dataset_full.obs_descriptors['stim']
        folds = self.dataset_full.obs_descriptors['fold']
        np.testing.assert_array_equal(stim[:self.n_fold], ['all_z'] * self.n_fold)
        np.testing.assert_array_equal(stim[-self.n_fold:], ['all_c'] * self.n_fold)
        np.testing.assert_array_equal(folds[:self.n_fold], np.arange(self.n_fold))
        np.testing.assert_array_equal(folds[-self.n_fold:], np.arange(self.n_fold))
        assert np.all(self.dataset_full.measurements[:self.n_fold] == 0)
        assert len(stim) == len(folds) == self.dataset_full.measurements.shape[0]

    def test_all_c_norm(self):
        all_c = self.dataset_full.measurements[-1]
        mean_norm = np.mean(np.linalg.norm(self.patterns_orig, axis=1))
        np.testing.assert_allclose(np.linalg.norm(all_c), mean_norm)

    def test_input_not_modified(self):
        stim = np.repeat(np.arange(self.n_stim), self.n_fold)
        obs = {'stim': stim, 'fold': np.tile(np.arange(self.n_fold), self.n_stim)}
        desc = {'subj': 1}
        rsd.FramedDataset(measurements=self.patterns_orig, descriptors=desc, obs_descriptors=obs,
                          cond_descriptor='stim')
        np.testing.assert_array_equal(obs['stim'], stim)
        assert desc == {'subj': 1}

    def test_list_descriptors(self):
        stim = list(np.repeat(np.arange(self.n_stim), self.n_fold))
        folds = list(np.tile(np.arange(self.n_fold), self.n_stim))
        ds = rsd.FramedDataset(measurements=self.patterns_orig,
                               obs_descriptors={'stim': stim, 'fold': folds},
                               cond_descriptor='stim')
        assert ds.measurements.shape[0] == self.n_trials + 2 * self.n_fold

    def test_no_other_descriptors(self):
        ds = rsd.FramedDataset(measurements=self.patterns_orig[:self.n_stim],
                               obs_descriptors={'stim': np.arange(self.n_stim)},
                               cond_descriptor='stim')
        assert ds.measurements.shape[0] == self.n_stim + 2
        assert ds.get_sigmak().shape == (self.n_stim + 2, self.n_stim + 2)

    def test_only_observed_combinations(self):
        # two runs with different folds: framing patterns only for the 4 (run, fold) pairs that exist
        stim = np.tile(np.arange(5), 4)
        run = np.repeat([0, 0, 1, 1], 5)
        fold = np.repeat([0, 1, 2, 3], 5)
        ds = rsd.FramedDataset(measurements=self.rng.random((20, self.n_channel)),
                               obs_descriptors={'stim': stim, 'run': run, 'fold': fold},
                               cond_descriptor='stim')
        assert ds.measurements.shape[0] == 20 + 2 * 4

    def test_reserved_labels(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:2],
                              obs_descriptors={'stim': np.array(['all_z', 'a'])},
                              cond_descriptor='stim')

    def test_rdm_from_framed(self):
        import rsatoolbox.rdm as rsr
        rdms = rsr.calc_rdm(self.dataset_full, method='crossnobis', descriptor='stim',
                            cv_descriptor='fold')
        assert rdms.n_cond == self.n_stim + 2
