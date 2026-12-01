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

    def _framed_inds(self, ds):
        labels = list(np.unique(ds.obs_descriptors['stim']))  # calc_rdm's (alphabetical) order
        return labels.index('all_z'), labels.index('all_c')

    def test_sigmak(self):
        sigma_k_fromdata = self.dataset_full.get_sigmak(from_data=True, cv_desc='fold')
        sigma_k_notdata = self.dataset_full.get_sigmak(from_data=False, cv_desc='fold')
        assert sigma_k_fromdata.shape == (self.n_stim + 2, self.n_stim + 2)
        assert sigma_k_notdata.shape == (self.n_stim + 2, self.n_stim + 2)
        i_z, i_c = self._framed_inds(self.dataset_full)
        for i in (i_z, i_c):
            assert sigma_k_notdata[i, i] == 0
            assert np.all(sigma_k_fromdata[i, :] == 0) and np.all(sigma_k_fromdata[:, i] == 0)
        real = [i for i in range(self.n_stim + 2) if i not in (i_z, i_c)]
        assert np.all(np.diag(sigma_k_notdata)[real] == 1)
        assert np.all(np.diag(sigma_k_fromdata)[real] > 0)

    def test_mask(self):
        mask = self.dataset_full.get_framed_rdm_mask()
        assert mask.shape == (self.n_stim + 2, self.n_stim + 2)
        # rows and columns of the two framing patterns: (n+2)^2 - n^2 entries
        assert mask.sum() == 4 * (self.n_stim + 2) - 4
        i_z, i_c = self._framed_inds(self.dataset_full)
        assert mask[i_z, i_z] == 1 and mask[i_c, i_c] == 1 and mask[i_z, i_c] == 1

    def test_mask_matches_rdm_order(self):
        # stimuli listed in reverse, so first-appearance order differs from calc_rdm's sorted order
        import rsatoolbox.rdm as rsr
        stim = np.repeat(np.arange(self.n_stim)[::-1], self.n_fold)
        folds = np.tile(np.arange(self.n_fold), self.n_stim)
        ds = rsd.FramedDataset(measurements=self.patterns_orig, obs_descriptors={'stim': stim, 'fold': folds},
                               cond_descriptor='stim')
        rdm = rsr.calc_rdm(ds, method='crossnobis', descriptor='stim', cv_descriptor='fold')
        rdm_labels = list(rdm.pattern_descriptors['stim'])
        mask = ds.get_framed_rdm_mask()
        framed = [rdm_labels.index('all_z'), rdm_labels.index('all_c')]
        expected = np.zeros_like(mask)
        expected[framed, :] = expected[:, framed] = 1
        np.testing.assert_array_equal(mask, expected)
        sigma_k = ds.get_sigmak(from_data=True, cv_desc='fold')
        for i in framed:
            assert np.all(sigma_k[i, :] == 0)

    def test_sigmak_reordered_from_data(self):
        # same patterns per stimulus, rows in reversed stimulus order: sigma_k must be identical
        stim = np.repeat(np.arange(self.n_stim), self.n_fold)
        folds = np.tile(np.arange(self.n_fold), self.n_stim)
        idx = np.concatenate([np.where(stim == s)[0] for s in range(self.n_stim)[::-1]])
        ds_rev = rsd.FramedDataset(measurements=self.patterns_orig[idx],
                                   obs_descriptors={'stim': stim[idx], 'fold': folds[idx]},
                                   cond_descriptor='stim')
        np.testing.assert_allclose(ds_rev.get_sigmak(from_data=True, cv_desc='fold'),
                                   self.dataset_full.get_sigmak(from_data=True, cv_desc='fold'))

    def test_sigmak_from_data_label_indexed(self):
        # build the expected matrix by label lookup, independently of the permutation in get_sigmak
        from rsatoolbox.data.noise import sigmak_from_measurements
        from rsatoolbox.util.data_utils import get_unique_unsorted
        ds = self.dataset_full
        raw = sigmak_from_measurements(ds, 'stim', 'fold', ds.descriptors['noise'][0])
        first = list(get_unique_unsorted(ds.obs_descriptors['stim']))
        labels = list(np.unique(ds.obs_descriptors['stim']))
        expected = np.array([[raw[first.index(a), first.index(b)] for b in labels] for a in labels])
        np.testing.assert_array_equal(ds.get_sigmak(from_data=True, cv_desc='fold'), expected)

    def test_real_all_z_label_without_framing(self):
        ds = rsd.FramedDataset(measurements=self.patterns_orig[:3],
                               obs_descriptors={'stim': np.array(['a', 'all_z', 'all_c'])},
                               cond_descriptor='stim', include_all_zeros=False, all_c_scale=None)
        assert ds.get_framed_rdm_mask().sum() == 0
        np.testing.assert_array_equal(ds.get_sigmak(), np.eye(3))

    def test_label_collision_list(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:2],
                              obs_descriptors={'stim': [1, '1']},
                              cond_descriptor='stim')

    def test_bytes_reserved_label(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:2],
                              obs_descriptors={'stim': np.array([b'all_z', b'a'])},
                              cond_descriptor='stim')

    def test_label_collision_list_no_framing(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:2], obs_descriptors={'stim': [1, '1']},
                              cond_descriptor='stim', include_all_zeros=False, all_c_scale=None)

    def test_multicolumn_descriptor(self):
        ds = rsd.FramedDataset(measurements=self.patterns_orig[:2],
                               obs_descriptors={'stim': ['a', 'b'], 'position': np.array([[0, 1], [1, 0]])},
                               cond_descriptor='stim')
        assert ds.measurements.shape[0] == 2 + 2 * 2
        assert ds.obs_descriptors['position'].shape == (6, 2)

    def test_label_mapping_not_one_to_one(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:3],
                              obs_descriptors={'stim': np.array([1, '1', 1.0], dtype=object)},
                              cond_descriptor='stim')

    def test_column_cond_descriptor(self):
        ds = rsd.FramedDataset(measurements=self.patterns_orig[:2],
                               obs_descriptors={'stim': np.array([['a'], ['b']])},
                               cond_descriptor='stim')
        np.testing.assert_array_equal(ds.obs_descriptors['stim'], ['all_z', 'a', 'b', 'all_c'])

    def test_n_obs(self):
        assert self.dataset_full.n_obs == self.dataset_full.measurements.shape[0]
        assert self.dataset_basic.n_obs == self.n_trials

    def test_labels_kept_without_framing(self):
        np.testing.assert_array_equal(self.dataset_basic.obs_descriptors['stim'],
                                      np.repeat(np.arange(self.n_stim), self.n_fold))

    def test_label_collision(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig[:2],
                              obs_descriptors={'stim': np.array([1, '1'], dtype=object)},
                              cond_descriptor='stim')

    def test_noise_shape(self):
        with self.assertRaises(ValueError):
            rsd.FramedDataset(measurements=self.patterns_orig,
                              obs_descriptors={'stim': np.repeat(np.arange(self.n_stim), self.n_fold)},
                              cond_descriptor='stim', noise=np.eye(self.n_channel + 1))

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
