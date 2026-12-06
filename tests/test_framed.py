"""
Tests for Framed RSA
"""
import unittest
from unittest import expectedFailure
import rsatoolbox.data as rsd
import numpy as np
from numpy.testing import assert_allclose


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

    def test_copy_and_sort_stored_rows(self):
        original = self.dataset_full
        copied = original.copy()
        assert isinstance(copied, rsd.FramedDataset)
        assert copied.sort_by('stim') is copied
        order = np.argsort(original.obs_descriptors['stim'], kind='stable')
        np.testing.assert_array_equal(copied.measurements, original.measurements[order])
        np.testing.assert_array_equal(copied.get_sigmak(), original.get_sigmak())
        copied.descriptors['noise'][0][0, 0] = 2
        assert original.descriptors['noise'][0][0, 0] == 1

    def test_observation_selections(self):
        ds = self.dataset_full
        for part in [ds.subset_obs('stim', ['1', 'all_c']), ds.subset_obs('stim', 'missing'),
                     *ds.split_obs('stim')]:
            assert isinstance(part, rsd.FramedDataset)
            labels = np.unique(part.obs_descriptors['stim'])
            selection = np.isin(ds.obs_descriptors['stim'], labels)
            np.testing.assert_array_equal(part.measurements, ds.measurements[selection])
            framed = np.isin(labels, ['all_c', 'all_z'])
            assert part.descriptors['n_framing_patterns'] == framed.sum()
            np.testing.assert_array_equal(part.get_framed_rdm_mask(), framed[:, None] | framed)
            np.testing.assert_array_equal(np.diag(part.get_sigmak()), ~framed)
        assert ds.descriptors['n_framing_patterns'] == 2

    def test_channel_selections(self):
        noise = np.diag([1., 2., 3.]) + 0.25
        ds = rsd.FramedDataset(self.patterns_orig[:2, :3], noise=noise,
                               obs_descriptors={'stim': [1, 2]}, cond_descriptor='stim',
                               channel_descriptors={'roi': ['a', 'b', 'a']})
        for part, inds in zip([ds.subset_channel('roi', 'a'), *ds.split_channel('roi')],
                              [[0, 2], [0, 2], [1]]):
            assert isinstance(part, rsd.FramedDataset)
            np.testing.assert_array_equal(part.measurements, ds.measurements[:, inds])
            np.testing.assert_array_equal(part.descriptors['noise'][0], noise[np.ix_(inds, inds)])
        np.testing.assert_array_equal(ds.descriptors['noise'][0], noise)

    def test_odd_even_stored_rows(self):
        ds = self.dataset_full
        plain = rsd.Dataset(ds.measurements, obs_descriptors=ds.obs_descriptors)
        for method, keys in [('odd_even_split', ('stim',)),
                             ('nested_odd_even_split', ('fold', 'stim'))]:
            actual = getattr(ds, method)(*keys)
            expected = getattr(plain, method)(*keys)
            for part, reference in zip(actual, expected):
                assert isinstance(part, rsd.FramedDataset)
                np.testing.assert_array_equal(part.measurements, reference.measurements)
                framed = np.isin(np.unique(reference.obs_descriptors['stim']), ['all_z', 'all_c'])
                np.testing.assert_array_equal(np.diag(part.get_sigmak()), ~framed)
        _, empty = ds.subset_obs('stim', '1').odd_even_split('stim')
        assert empty.n_obs == 0 and empty.get_sigmak().shape == (0, 0)

    def test_round_trip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        ds = self.dataset_full.subset_obs('stim', ['2', 'all_c'])
        with TemporaryDirectory() as folder:
            for fmt in ['pkl', 'hdf5']:
                filename = str(Path(folder) / ('dataset.' + fmt))
                ds.save(filename, file_type=fmt)
                loaded = rsd.load_dataset(filename)
                assert isinstance(loaded, rsd.FramedDataset)
                np.testing.assert_array_equal(loaded.measurements, ds.measurements)
                np.testing.assert_array_equal(loaded.obs_descriptors['stim'], ds.obs_descriptors['stim'])
                assert isinstance(loaded.descriptors['noise'], list)
                np.testing.assert_array_equal(loaded.descriptors['noise'], ds.descriptors['noise'])
                np.testing.assert_array_equal(loaded.get_sigmak(), ds.get_sigmak())

    def test_merge_framed_precision(self):
        from rsatoolbox.data.ops import merge_datasets
        first = self.dataset_full
        second = first.copy()
        merged = merge_datasets([first, second])
        assert type(merged) is rsd.Dataset
        np.testing.assert_array_equal(merged.measurements, np.vstack([first.measurements] * 2))
        np.testing.assert_array_equal(merged.descriptors['noise'], first.descriptors['noise'])
        second.descriptors['noise'][0][0, 0] = 2
        merged = merge_datasets([first, second])
        assert 'noise' not in merged.descriptors
        assert len(merged.obs_descriptors['noise']) == merged.n_obs
        for row, source in [(0, first), (first.n_obs, second)]:
            np.testing.assert_array_equal(merged.obs_descriptors['noise'][row], source.descriptors['noise'])

    def test_mixed_column_condition_collision(self):
        with self.assertRaisesRegex(ValueError, 'one to one'):
            rsd.FramedDataset(self.patterns_orig[:2], obs_descriptors={'stim': [[1], ['1']]},
                              cond_descriptor='stim')

    def test_mean_from_framed_rdm(self):
        """Each pattern's mean activation can be recovered from the framed RDM

        Recovering the means is what framing adds to an ordinary RDM. The test frames
        four noise-free patterns and computes their Euclidean RDM. For each pattern, it
        computes the mean from three distances: pattern to all-zero, pattern to all-c,
        and all-zero to all-c (framed RSA preprint, Eq. 8). The result must equal the
        pattern's actual mean.
        """
        from rsatoolbox.data import FramedDataset
        from rsatoolbox.rdm import calc_rdm
        patterns = self.rng.random((4, self.n_channel))
        ds = FramedDataset(patterns, obs_descriptors={'stim': np.arange(4)},
                           cond_descriptor='stim')
        rdm = calc_rdm(ds, method='euclidean', descriptor='stim')
        d = rdm.get_matrices()[0]
        labels = list(rdm.pattern_descriptors['stim'])
        i_z, i_c = labels.index('all_z'), labels.index('all_c')
        # the value c of the all-c pattern: d(0,c) = n * c^2 / n = c^2
        c = np.sqrt(d[i_z, i_c])
        for s, pattern in enumerate(patterns):
            i_s = labels.index(str(s))  # FramedDataset stores condition labels as strings
            # Eq. 8 divides by 2nc; calc_rdm has already divided the distances by n
            mean = (d[i_z, i_c] + d[i_z, i_s] - d[i_s, i_c]) / (2 * c)
            self.assertAlmostEqual(mean, pattern.mean())

    def test_all_c_whitened_norm(self):
        """With a noise precision matrix, the all-c pattern is as large as the average
        pattern after whitening

        Tying the size of c to the patterns makes the frame independent of the
        measurement units and the number of channels; with a noise precision matrix,
        sizes are measured after whitening (framed RSA preprint, pp. 6-7). The test
        frames four patterns with a diagonal precision matrix, so whitening scales each
        channel by the square root of its precision. It checks that the all-c pattern
        has the same value in every channel, and that its whitened norm equals the mean
        whitened norm of the patterns (the default all_c_scale=1).
        """
        from rsatoolbox.data import FramedDataset
        patterns = self.patterns_orig[:4]
        noise = np.diag(np.linspace(0.5, 2, self.n_channel))
        ds = FramedDataset(
            patterns,
            obs_descriptors={'stim': np.arange(4)},
            cond_descriptor='stim',
            noise=noise,
        )
        all_c = ds.subset_obs('stim', 'all_c').measurements[0]
        whitening = np.sqrt(np.diag(noise))  # per channel, as the noise is diagonal
        assert_allclose(all_c, all_c[0])
        mean_pattern_norm = np.mean(np.linalg.norm(patterns * whitening, axis=1))
        all_c_norm = np.linalg.norm(all_c * whitening)
        assert_allclose(all_c_norm, mean_pattern_norm)

    @expectedFailure
    def test_whitened_self_comparison(self):
        """A framed RDM compared with itself using the framed V (frame-aware
        sigma_k and the RDM's own distances, with and without the frame mask)
        gives similarity 1 for both whitened comparators

        Currently fails: the distance between the all-zero and all-c patterns
        has zero variance, so V has an all-zero row and the result is NaN.
        """
        from rsatoolbox.rdm import calc_rdm, compare, get_v
        ds = self.dataset_full
        rdm = calc_rdm(ds, method='crossnobis', descriptor='stim', cv_descriptor='fold')
        sigma_k = ds.get_sigmak()
        for mask in [None, ds.get_framed_rdm_mask()]:
            v = get_v(rdm.n_cond, sigma_k=sigma_k, rdm=rdm, rdm_mask=mask)
            for method in ['cosine_cov', 'corr_cov']:
                assert_allclose(compare(rdm, rdm, method=method, v=v), 1)
