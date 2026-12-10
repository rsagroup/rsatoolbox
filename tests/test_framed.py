"""Tests for framed RSA: framing a dataset, the helpers for the covariance of
framed RDMs, and the workflow as a whole
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestFramed(TestCase):

    def test_framing_mask(self):
        """The mask marks every distance that involves a frame pattern

        Two stimuli and the two frame patterns (all-zero and all-c). The rows
        and columns of the frame patterns are 1, the stimulus-stimulus
        distances are 0.
        """
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(
            dissimilarities=np.arange(6, dtype=float).reshape(1, 6),
            pattern_descriptors={'framing': ['original', 'original', 'all_z', 'all_c']}
        )
        assert_array_equal(rdms.get_framing_mask(), [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ])

    def test_framing_mask_without_framing(self):
        """RDMs of data that were not framed have no framing pattern descriptor"""
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(dissimilarities=np.arange(6, dtype=float).reshape(1, 6))
        with self.assertRaisesRegex(ValueError, 'framing'):
            rdms.get_framing_mask()

    def test_sigmak_identity_framed(self):
        """Frame patterns have no noise: zero rows and columns, in the RDM's order

        The frame patterns are placed between the stimuli, as after reordering
        the RDM, so the zeros must follow the RDM's order.
        """
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.data.noise import sigmak_identity
        rdms = RDMs(
            dissimilarities=np.arange(6, dtype=float).reshape(1, 6),
            pattern_descriptors={'framing': ['original', 'all_z', 'original', 'all_c']}
        )
        assert_array_equal(sigmak_identity(rdms), np.diag([1, 0, 1, 0]))

    def test_sigmak_identity_not_framed(self):
        """Without frame patterns, every condition has equal, independent noise"""
        from rsatoolbox.rdm.rdms import RDMs
        from rsatoolbox.data.noise import sigmak_identity
        rdms = RDMs(dissimilarities=np.arange(6, dtype=float).reshape(1, 6))
        assert_array_equal(sigmak_identity(rdms), np.eye(4))

    def test_framing_kept_for_list_of_datasets(self):
        """calc_rdm on a list of framed datasets keeps the framing pattern descriptor,
        and the frame patterns of the datasets line up"""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        rng = np.random.default_rng(0)
        framed = []
        for _ in range(2):
            dataset = Dataset(rng.random((6, 2)), obs_descriptors={'stim': [0, 1, 2] * 2})
            framed.append(dataset.frame('stim'))
        rdms = calc_rdm(framed, descriptor='stim')
        assert_array_equal(rdms.pattern_descriptors['framing'], ['original'] * 3 + ['all_z', 'all_c'])

    def test_sigmak_from_measurements_framed(self):
        """sigma_k estimated from framed data fits the framed RDM as it is

        The frame patterns have no noise, so their rows and columns are zero,
        and the conditions are in the RDM's order: the string labels 'all_c'
        and 'all_z' sort between the stimuli.

        Data as in test_sigmak.py: one channel, two folds, conditions measured
        in the order c, a, d, b, each deviating from its mean by +s in one fold
        and -s in the other, with s = 1, 2, 3, 4 for a, b, c, d; so
        sigma_k = 2 s s', with s = 0 for the frames.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import sigmak_from_measurements
        from rsatoolbox.rdm.calc import calc_rdm
        s = np.array([3., 1., 4., 2.])  # c, a, d, b
        ds = Dataset(np.concatenate([s, -s]).reshape(-1, 1),
                     obs_descriptors={'stim': ['c', 'a', 'd', 'b'] * 2,
                                      'fold': [0] * 4 + [1] * 4})
        framed = ds.frame('stim')
        rdm = calc_rdm(framed, method='crossnobis', descriptor='stim', cv_descriptor='fold')
        sigma_k = sigmak_from_measurements(framed, 'stim', 'fold')
        assert_array_equal(rdm.pattern_descriptors['stim'],
                           ['a', 'all_c', 'all_z', 'b', 'c', 'd'])
        s_rdm = np.array([1, 0, 0, 2, 3, 4])
        assert_allclose(sigma_k, 2 * np.outer(s_rdm, s_rdm))

    def test_whitened_comparison_leaves_out_frame_pair(self):
        """The distance between the two frame patterns is left out

        It has no noise, so its row of V would be zero. The result equals
        that of the same RDMs with this distance set to NaN by hand.
        """
        from rsatoolbox.rdm.compare import compare
        from rsatoolbox.rdm.rdms import RDMs
        framing = {'framing': ['original', 'original', 'all_z', 'all_c']}
        rdm1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]), pattern_descriptors=framing)
        rdm2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]), pattern_descriptors=framing)
        by_hand1 = RDMs(np.array([[1., 2., 3., 4., 5., np.nan]]))
        by_hand2 = RDMs(np.array([[2., 1., 4., 3., 6., np.nan]]))
        v = np.eye(6)
        for method in ['cosine_cov', 'corr_cov']:
            assert_array_equal(compare(rdm1, rdm2, method, v=v),
                               compare(by_hand1, by_hand2, method, v=v))

    def test_unwhitened_comparison_keeps_frame_pair(self):
        """Comparisons without V use the distance between the frame patterns"""
        from rsatoolbox.rdm.compare import compare
        from rsatoolbox.rdm.rdms import RDMs
        framing = {'framing': ['original', 'original', 'all_z', 'all_c']}
        rdm1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]), pattern_descriptors=framing)
        rdm2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]), pattern_descriptors=framing)
        plain1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]))
        plain2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]))
        assert_array_equal(compare(rdm1, rdm2, 'cosine'), compare(plain1, plain2, 'cosine'))

    def test_frame_integer_labels(self):
        """Integer labels: the frame patterns get the two largest int64 values

        These labels are the same for every dataset, so frame patterns line up
        when the RDMs of several datasets are combined, and they sort last,
        all-zero before all-c. The stimulus labels are kept.
        """
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((6, 3)), obs_descriptors={
            'stim': np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
            'fold': [0, 0, 0, 1, 1, 1]})
        framed = ds.frame('stim')
        stim = np.asarray(framed.obs_descriptors['stim'])
        framing = np.asarray(framed.obs_descriptors['framing'])
        top = np.iinfo(np.int64).max
        self.assertEqual(stim.dtype, np.int64)
        assert_array_equal(stim[framing == 'original'], [0, 1, 2, 0, 1, 2])
        assert_array_equal(stim[framing == 'all_z'], [top - 1, top - 1])
        assert_array_equal(stim[framing == 'all_c'], [top, top])

    def test_frame_string_labels(self):
        """String labels: the frame patterns are labelled 'all_z' and 'all_c'"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((4, 3)), obs_descriptors={
            'stim': ['a', 'b', 'a', 'b'], 'fold': [0, 0, 1, 1]})
        framed = ds.frame('stim')
        stim = np.asarray(framed.obs_descriptors['stim'])
        framing = np.asarray(framed.obs_descriptors['framing'])
        assert_array_equal(stim[framing == 'original'], ['a', 'b', 'a', 'b'])
        assert_array_equal(stim[framing == 'all_z'], ['all_z', 'all_z'])
        assert_array_equal(stim[framing == 'all_c'], ['all_c', 'all_c'])

    def test_frame_float_labels(self):
        """Float labels have no safe frame labels; use integers or strings"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': [0.5, 1.5]})
        with self.assertRaises(ValueError):
            ds.frame('stim')

    def test_frame_custom_labels(self):
        """labels= sets the labels of the all-zero and all-c patterns"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': [0, 1]})
        framed = ds.frame('stim', labels=(100, 101))
        stim = np.asarray(framed.obs_descriptors['stim'])
        framing = np.asarray(framed.obs_descriptors['framing'])
        assert_array_equal(stim[framing == 'all_z'], [100])
        assert_array_equal(stim[framing == 'all_c'], [101])

    def test_frame_invalid_labels(self):
        """labels= must not be in use already by a stimulus, and must match the labels' type"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': [0, 1]})
        with self.assertRaises(ValueError):
            ds.frame('stim', labels=(1, 101))
        with self.assertRaises(ValueError):
            ds.frame('stim', labels=('z', 'c'))

    def test_frame_marker_and_descriptor(self):
        """The framing descriptor marks each row; the dataset records the
        condition descriptor that was framed
        """
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((4, 3)), obs_descriptors={
            'stim': [0, 1, 0, 1], 'fold': [0, 0, 1, 1]})
        framed = ds.frame('stim')
        framing = list(framed.obs_descriptors['framing'])
        self.assertEqual(framing.count('original'), 4)
        self.assertEqual(framing.count('all_z'), 2)
        self.assertEqual(framing.count('all_c'), 2)
        self.assertEqual(framed.descriptors['frame_descriptor'], 'stim')

    def test_frame_existing_marker(self):
        """A dataset that already has a framing descriptor can't be framed"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={
            'stim': [0, 1], 'framing': ['x', 'y']})
        with self.assertRaises(ValueError):
            ds.frame('stim')

    def test_frame_observed_combinations(self):
        """One all-zero and one all-c pattern per combination of the other
        descriptors that occurs in the data

        Two runs with two folds each: 4 of the 8 (run, fold) pairs occur.
        """
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((20, 3)), obs_descriptors={
            'stim': np.tile(np.arange(5), 4),
            'run': np.repeat([0, 0, 1, 1], 5),
            'fold': np.repeat([0, 1, 2, 3], 5)})
        framed = ds.frame('stim')
        self.assertEqual(framed.n_obs, 20 + 2 * 4)

    def test_frame_options(self):
        """all_c_scale=None leaves out the all-c pattern, include_all_zeros=False
        the all-zero pattern
        """
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': [0, 1]})
        no_c = list(ds.frame('stim', all_c_scale=None).obs_descriptors['framing'])
        no_z = list(ds.frame('stim', include_all_zeros=False).obs_descriptors['framing'])
        self.assertEqual(no_c, ['original', 'original', 'all_z'])
        self.assertEqual(no_z, ['original', 'original', 'all_c'])

    def test_frame_returns_new_dataset(self):
        """The original dataset is unchanged"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), descriptors={'subj': 1},
                     obs_descriptors={'stim': [0, 1]})
        ds.frame('stim')
        self.assertEqual(ds.n_obs, 2)
        self.assertNotIn('framing', ds.obs_descriptors)
        self.assertEqual(ds.descriptors, {'subj': 1})

    def test_frame_condition_descriptor_shape(self):
        """The condition descriptor must hold one integer or string per row"""
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': np.array([[0], [1]])})
        with self.assertRaises(ValueError):
            ds.frame('stim')
        ds = Dataset(np.ones((2, 3)), obs_descriptors={'stim': np.array([b'a', b'b'])})
        with self.assertRaises(ValueError):
            ds.frame('stim')

    def test_frame_temporal_dataset(self):
        """Framing data over time is not supported"""
        from rsatoolbox.data.dataset import TemporalDataset
        ds = TemporalDataset(np.ones((2, 3, 4)), obs_descriptors={'stim': [0, 1]})
        with self.assertRaises(NotImplementedError):
            ds.frame('stim')

    def test_all_c_whitened_norm(self):
        """With a noise precision matrix, the all-c pattern is as large as the
        average pattern after whitening

        Tying the size of c to the patterns makes the frame independent of the
        measurement units and the number of channels; with a noise precision
        matrix, sizes are measured after whitening (framed RSA preprint,
        pp. 6-7). The test frames four patterns with a diagonal precision
        matrix, so whitening scales each channel by the square root of its
        precision. It checks that the all-c pattern has the same value in every
        channel, and that its whitened norm equals the mean whitened norm of
        the patterns (the default all_c_scale=1).
        """
        from rsatoolbox.data.dataset import Dataset
        rng = np.random.default_rng(0)
        patterns = rng.normal(size=(4, 10))
        noise = np.diag(np.linspace(0.5, 2, 10))
        framed = Dataset(patterns, obs_descriptors={'stim': np.arange(4)}).frame(
            'stim', noise=noise)
        all_c = framed.subset_obs('framing', 'all_c').measurements[0]
        whitening = np.sqrt(np.diag(noise))  # per channel, as the noise is diagonal
        assert_allclose(all_c, all_c[0])
        mean_pattern_norm = np.mean(np.linalg.norm(patterns * whitening, axis=1))
        assert_allclose(np.linalg.norm(all_c * whitening), mean_pattern_norm)

    def test_all_c_from_condition_means(self):
        """The size of c follows the condition patterns, not the single measurements

        Each of four patterns is measured twice, as pattern + e and pattern - e,
        so the condition means are exactly the patterns. The all-c pattern must
        have the mean norm of the patterns (framed RSA preprint, pp. 6-7); the
        mean norm of the single measurements is larger, as it includes the noise.
        """
        from rsatoolbox.data import Dataset
        rng = np.random.default_rng(0)
        patterns = rng.normal(size=(4, 10))
        noise = rng.normal(size=(4, 10))
        measurements = np.vstack([patterns + noise, patterns - noise])
        data = Dataset(
            measurements,
            obs_descriptors={
                'stim': np.tile(np.arange(4), 2),
                'run': np.repeat([0, 1], 4),
            },
        )
        all_c = data.frame('stim').subset_obs('framing', 'all_c').measurements[0]
        assert_allclose(
            np.linalg.norm(all_c),
            np.mean(np.linalg.norm(patterns, axis=1)),
        )
        self.assertLess(
            np.linalg.norm(all_c),
            np.mean(np.linalg.norm(measurements, axis=1)),
        )

    def test_framing_mask_v(self):
        """With the framing mask, V follows the paper's procedure (p. 15)

        The test frames 8 noisy patterns measured in 3 runs and computes the
        crossnobis RDM. With the framing mask, the signal term drops the
        contrasts of the stimulus-to-stimulus pairs: V entries that involve such
        a pair equal the noise term alone, entries among the other pairs equal
        those of the unmasked V, and V without the noiseless 0-c pair is
        positive definite.
        """
        from rsatoolbox.data import Dataset, sigmak_identity
        from rsatoolbox.rdm import calc_rdm, get_v
        rng = np.random.default_rng(0)
        n_stim, n_channel, n_run = 8, 40, 3
        patterns = rng.normal(0.3, 1, size=(n_stim, n_channel))
        noise = 0.3 * rng.normal(size=(n_run * n_stim, n_channel))
        data = Dataset(
            np.tile(patterns, (n_run, 1)) + noise,
            obs_descriptors={
                'stim': np.tile(np.arange(n_stim), n_run),
                'run': np.repeat(np.arange(n_run), n_stim),
            },
        )
        rdm = calc_rdm(
            data.frame('stim'),
            method='crossnobis',
            descriptor='stim',
            cv_descriptor='run',
        )
        sigma_k = sigmak_identity(rdm)
        masked = get_v(
            sigma_k=sigma_k,
            rdm=rdm,
            rdm_mask=rdm.get_framing_mask(),
        ).toarray()
        full = get_v(sigma_k=sigma_k, rdm=rdm).toarray()
        noise_only = get_v(rdm.n_cond, sigma_k=sigma_k).toarray() / (n_run - 1)

        # one entry per pair of conditions (i, j), in the order of V
        is_frame = np.asarray(rdm.pattern_descriptors['framing']) != 'original'
        i, j = np.triu_indices(rdm.n_cond, 1)
        # pairs of two stimuli: dropped from the signal term by the mask
        stim_pair = ~is_frame[i] & ~is_frame[j]
        # all other pairs (stimulus to 0 or c, and 0 to c): kept
        other = ~stim_pair
        # the pair 0-c: no noise, so it is left out of the positive-definiteness check
        frame_pair = is_frame[i] & is_frame[j]
        kept = ~frame_pair

        assert_allclose(masked[stim_pair], noise_only[stim_pair])
        assert_allclose(masked[:, stim_pair], noise_only[:, stim_pair])
        assert_allclose(masked[np.ix_(other, other)], full[np.ix_(other, other)])
        self.assertGreater(np.linalg.eigvalsh(masked[np.ix_(kept, kept)]).min(), 0)

    def test_mean_from_framed_rdm(self):
        """Each pattern's mean activation can be recovered from the framed RDM

        Recovering the means is what framing adds to an ordinary RDM. The test
        frames four noise-free patterns and computes their Euclidean RDM. For
        each pattern, it computes the mean from three distances: pattern to
        all-zero, pattern to all-c, and all-zero to all-c (framed RSA preprint,
        Eq. 8). The result must equal the pattern's actual mean.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        rng = np.random.default_rng(0)
        patterns = rng.random((4, 10))
        framed = Dataset(patterns, obs_descriptors={'stim': np.arange(4)}).frame('stim')
        rdm = calc_rdm(framed, method='euclidean', descriptor='stim')
        d = rdm.get_matrices()[0]
        labels = list(rdm.pattern_descriptors['stim'])
        framing = list(rdm.pattern_descriptors['framing'])
        i_z, i_c = framing.index('all_z'), framing.index('all_c')
        # the value c of the all-c pattern: d(0,c) = n * c^2 / n = c^2
        c = np.sqrt(d[i_z, i_c])
        for s, pattern in enumerate(patterns):
            i_s = labels.index(s)
            # Eq. 8 divides by 2nc; calc_rdm has already divided the distances by n
            mean = (d[i_z, i_c] + d[i_z, i_s] - d[i_s, i_c]) / (2 * c)
            self.assertAlmostEqual(mean, pattern.mean())

    def test_whitened_self_comparison(self):
        """A framed RDM compared with itself using the framed V gives 1

        V is computed from sigma_k with zeros for the frame patterns and the
        RDM's own distances, with and without the framing mask. The distance
        between the two frame patterns has no noise, so its row of V is zero;
        the whitened comparisons leave it out.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import sigmak_identity
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.compare import compare, get_v
        rng = np.random.default_rng(0)
        ds = Dataset(rng.random((50, 20)), obs_descriptors={
            'stim': np.repeat(np.arange(10), 5),
            'fold': np.tile(np.arange(5), 10)})
        rdm = calc_rdm(ds.frame('stim'), method='crossnobis', descriptor='stim',
                       cv_descriptor='fold')
        sigma_k = sigmak_identity(rdm)
        for mask in [None, rdm.get_framing_mask()]:
            v = get_v(sigma_k=sigma_k, rdm=rdm, rdm_mask=mask)
            for method in ['cosine_cov', 'corr_cov']:
                assert_allclose(compare(rdm, rdm, method=method, v=v), 1)

    def test_workflow_whitened_comparison(self):
        """Two framed crossnobis RDMs compared with the whitened comparators

        Two simulated subjects share the same 6 stimulus patterns, each measured
        in 4 folds with independent noise. For each subject the data are framed
        (the all-zero and all-c patterns are added) and a crossnobis RDM is
        computed. V is computed from the frame-aware sigma_k (zero noise for the
        two frame patterns) and the first subject's RDM.

        The distance between the all-zero and all-c patterns has no noise, so its
        row of V is zero and V can't be inverted. The whitened comparators
        therefore leave that entry out.

        The expected values were computed with this workflow. They agree to
        within 1e-5 with the whitened cosine x'W⁻¹y / sqrt(x'W⁻¹x · y'W⁻¹y),
        computed directly, where W is V without the left-out entry (for
        corr_cov, x and y are first centred).
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import sigmak_identity
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.compare import compare, get_v
        rng = np.random.default_rng(0)
        n_stim, n_fold, n_channel = 6, 4, 20
        stim = np.repeat(np.arange(n_stim), n_fold)
        fold = np.tile(np.arange(n_fold), n_stim)
        patterns = rng.normal(size=(n_stim, n_channel)) + 1
        rdms = []
        for _ in range(2):
            measurements = (np.repeat(patterns, n_fold, axis=0)
                            + rng.normal(size=(n_stim * n_fold, n_channel)))
            ds = Dataset(measurements, obs_descriptors={'stim': stim, 'fold': fold})
            rdms.append(calc_rdm(ds.frame('stim'), method='crossnobis',
                                 descriptor='stim', cv_descriptor='fold'))
        rdm_a, rdm_b = rdms
        v = get_v(sigma_k=sigmak_identity(rdm_a), rdm=rdm_a)
        assert_allclose(compare(rdm_a, rdm_b, method='cosine_cov', v=v), 0.94527, rtol=1e-5)
        assert_allclose(compare(rdm_a, rdm_b, method='corr_cov', v=v), 0.91397, rtol=1e-5)
