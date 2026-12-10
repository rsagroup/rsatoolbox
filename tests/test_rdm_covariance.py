"""Tests for get_v, which computes V: the covariance of the errors of an RDM's dissimilarities

Terms used in these tests:
- V: one row and column per dissimilarity (i.e. per pair of conditions). The diagonal
  holds the error variance of each dissimilarity; the off-diagonal entries hold the
  covariance between the errors of two dissimilarities.
- sigma_k: the n_cond x n_cond covariance of the measurement noise across conditions,
  e.g. noise shared by conditions measured close together in time. The default is the
  identity (independent noise of equal size for every condition). A 1-D array gives
  just the noise variance of each condition: it stands for a sigma_k matrix with
  those variances on its diagonal and zeros elsewhere.
- C: the contrast matrix, one row per pair (i, j) with +1 at i and -1 at j.
- Xi = C sigma_k C^T: the noise covariance of the pattern differences.
- Without an RDM, V = Xi∘Xi (elementwise square). With an RDM, an estimate of the
  true distances D, V also gets a signal term: for crossnobis,
  V = Xi∘Xi / (n_fold - 1) - Xi∘(C D C^T), with n_fold the number of
  crossvalidation folds.

Most examples use 3 conditions, so V is 3x3 over the pairs (0,1), (0,2), (1,2)
and the expected values can be checked by hand.

Reference: Taylor, Schütt & Kriegeskorte, "Framed RSA", bioRxiv
10.1101/2025.07.10.664257 (v2), Methods, Eq. 34. With the channel covariance set
to the identity, Eq. 34 equals 2 / (n_fold * n_channel) times what get_v returns
when it is given an RDM. For Euclidean and Mahalanobis distances (no crossvalidation),
get_v divides the noise term by n_fold, here the number of measurements averaged per
condition, instead of n_fold - 1. This case is not derived in the paper;
test_matches_simulated_covariance validates it for Euclidean.
"""
import warnings
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_almost_equal


class TestGetV(TestCase):

    def test_identity_sigma_k(self):
        """Default: identity sigma_k, no RDM (no signal term), so V = Xi∘Xi with Xi = C C^T

        Uses 4 conditions so that some pairs share no condition: their errors are
        independent, giving zeros on the anti-diagonal.
        """
        from rsatoolbox.rdm.compare import get_v
        assert_array_almost_equal(get_v(4).toarray(), [
            [4, 1, 1, 1, 1, 0],
            [1, 4, 1, 1, 0, 1],
            [1, 1, 4, 0, 1, 1],
            [1, 1, 0, 4, 1, 1],
            [1, 0, 1, 1, 4, 1],
            [0, 1, 1, 1, 1, 4]])

    def test_diagonal_sigma_k(self):
        """A 1-D sigma_k (the noise variance of each condition) gives the same V as a
        sigma_k matrix with those variances on its diagonal and zeros elsewhere
        (no noise correlation between conditions)"""
        from rsatoolbox.rdm.compare import get_v
        expected = [
            [9, 1, 4],
            [1, 16, 9],
            [4, 9, 25]]
        assert_array_almost_equal(get_v(3, sigma_k=np.array([1., 2, 3])).toarray(), expected)
        assert_array_almost_equal(get_v(3, sigma_k=np.diag([1., 2, 3])).toarray(), expected)

    def test_with_rdm(self):
        """An RDM adds a signal term to V that grows with the distances
        (crossnobis, n_fold=3, identity sigma_k)"""
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdm = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        # noise term Xi∘Xi / 2:      [[2, .5, .5], [.5, 2, .5], [.5, .5, 2]]
        # signal term -Xi∘(C D C^T): [[4, 0, 2], [0, 8, 4], [2, 4, 12]]
        assert_array_almost_equal(get_v(3, rdm=rdm).toarray(), [
            [6, 0.5, 2.5],
            [0.5, 10, 4.5],
            [2.5, 4.5, 14]])

    def test_with_rdm_euclidean_divides_by_n_fold(self):
        """Squared Euclidean distances divide the noise term by n_fold
        instead of n_fold - 1 (crossnobis)"""
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        euclidean = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='squared euclidean',
            descriptors={'n_fold': 2},
        )
        crossnobis = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        # both divide the noise term by 2: n_fold for Euclidean, n_fold - 1 for crossnobis
        assert_array_almost_equal(get_v(3, rdm=euclidean).toarray(),
                                  get_v(3, rdm=crossnobis).toarray())

    def test_n_cond_from_rdm(self):
        """Given an RDM, n_cond may be left out: it is taken from the RDM"""
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdm = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        assert_array_almost_equal(get_v(rdm=rdm).toarray(), get_v(3, rdm=rdm).toarray())

    def test_rdm_without_n_fold(self):
        """An RDM without n_fold is an error

        The signal term needs the number of independent measurements per condition.
        Crossvalidated RDMs record it as n_fold; others, like this Euclidean one,
        don't.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdm = RDMs(np.array([[1., 2, 3]]), dissimilarity_measure='squared euclidean')
        with self.assertRaises(ValueError):
            get_v(3, rdm=rdm)

    def test_several_rdms_warns(self):
        """An RDMs object with several RDMs gives a warning, and only the first is used

        The warning says how many RDMs were passed and that only the first is used.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdms = RDMs(
            np.array([[1., 2, 3], [4, 5, 6]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        first = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        with self.assertWarns(UserWarning) as warning:
            v = get_v(3, rdm=rdms)
        self.assertIn('2 RDMs', str(warning.warning))
        self.assertIn('only uses the first', str(warning.warning))
        assert_array_almost_equal(v.toarray(), get_v(3, rdm=first).toarray())

    def test_rdm_mask(self):
        """rdm_mask (n_cond x n_cond; 1 = keep, 0 = drop) zeroes the rows of the contrast
        matrix C for the dropped pairs in the signal term (framed RSA preprint, p. 15)

        Keeping only the distances that involve condition 0 drops pair (1, 2). Its row
        and column of V keep only the noise term; the rest of the signal term is unchanged.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdm = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        mask = np.array([
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 0]])
        # noise term Xi∘Xi / 2:      [[2, .5, .5], [.5, 2, .5], [.5, .5, 2]]
        # signal term without the contrast of pair (1, 2): [[4, 0, 0], [0, 8, 0], [0, 0, 0]]
        assert_array_almost_equal(get_v(3, rdm=rdm, rdm_mask=mask).toarray(), [
            [6, 0.5, 0.5],
            [0.5, 10, 0.5],
            [0.5, 0.5, 2]])

    def test_rdm_mask_uses_all_distances(self):
        """Kept entries still use the distances of dropped pairs: masking C is not the
        same as zeroing the dropped distances in the RDM

        With sigma_k covering all conditions, the signal term between the kept pairs
        (0, 1) and (0, 2) is Xi * (D01 + D02 - D12), which involves the dropped D12.
        """
        from rsatoolbox.rdm import RDMs, get_v
        rdm = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        mask = np.array([
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 0]])
        sigma_k = 0.5 * np.eye(3) + 0.5
        full = get_v(3, sigma_k=sigma_k, rdm=rdm).toarray()
        masked = get_v(3, sigma_k=sigma_k, rdm=rdm, rdm_mask=mask).toarray()
        assert_array_almost_equal(masked[:2, :2], full[:2, :2])

    def test_non_euclidean_rdm_warns(self):
        """get_v(rdm=) derives its signal term for Euclidean-like distances only; for
        other measures it warns but still returns V"""
        from rsatoolbox.rdm import RDMs, get_v
        for measure, warns in [('poisson_cv', True), ('correlation', True),
                               ('crossnobis', False), ('squared euclidean', False),
                               ('squared mahalanobis', False)]:
            rdm = RDMs(np.array([[1., 2, 3]]), dissimilarity_measure=measure,
                       descriptors={'n_fold': 3})
            with self.subTest(measure=measure), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                v = get_v(rdm=rdm)
                self.assertEqual(v.shape, (3, 3))
                self.assertEqual(any('get_v_poisson' in str(w.message) for w in caught), warns)

    def test_invalid_rdm_mask(self):
        """rdm_mask must be a symmetric n_cond x n_cond matrix of zeros and ones

        Anything else raises: e.g. an asymmetric mask would make V asymmetric.
        """
        from rsatoolbox.rdm.compare import get_v
        from rsatoolbox.rdm.rdms import RDMs
        rdm = RDMs(
            np.array([[1., 2, 3]]),
            dissimilarity_measure='crossnobis',
            descriptors={'n_fold': 3},
        )
        invalid = {
            'vector': np.ones(3),
            'wrong size': np.ones((4, 4)),
            'not 0 or 1': np.full((3, 3), 0.5),
            'asymmetric': np.triu(np.ones((3, 3))),
        }
        for name, mask in invalid.items():
            with self.subTest(name), self.assertRaises(ValueError):
                get_v(3, rdm=rdm, rdm_mask=mask)

    def test_rdm_mask_without_rdm(self):
        """rdm_mask applies to the RDM's distances, so it raises without an RDM"""
        from rsatoolbox.rdm.compare import get_v
        with self.assertRaises(ValueError):
            get_v(3, rdm_mask=np.ones((3, 3)))

    def test_matches_simulated_covariance(self):
        """Run a simulation that measures how RDM estimates covary, and check that V matches it

        We pick true patterns U (n_cond x n_channel) and simulate many experiments. In
        each experiment, every condition is measured once in each of n_fold runs, with
        noise that is correlated across conditions (sigma_k) but independent across
        channels and runs, as in the paper's noise model (Methods, p. 12). From each
        experiment we compute an RDM, once with crossnobis and once with Euclidean
        distances. How these RDMs vary across experiments is the covariance that
        get_v should predict.

        get_v returns this covariance up to the factor 2 / (n_fold * n_channel), which
        follows from the paper's Eq. 34, so the test compares the measured covariance
        with get_v times that factor. The patterns are scaled so that signal and noise
        are of similar size, which makes every term of V matter. Across 200 random
        seeds, the relative error between the measured and the predicted covariance was:

        - correct V: < 0.10
        - noise term divided by n_fold instead of n_fold - 1 (or the reverse): > 0.13
        - signal term half or twice as large: > 0.18 (5 seeds)
        - overall scale 20% too small or 25% too large: > 0.18 (5 seeds)
        - no signal term: > 0.36 (3 seeds)
        - no sigma_k: > 1.8 (3 seeds)

        The threshold of 0.12 separates the correct V from all of these mistakes.
        Errors much smaller than about 20%, in either term or in the overall scale,
        may go unnoticed.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.compare import get_v
        rng = np.random.default_rng(0)
        n_cond, n_channel, n_fold, n_sim = 4, 20, 3, 2000
        # noise variance 1 for each condition, correlation 0.5 between conditions
        sigma_k = 0.5 * np.eye(n_cond) + 0.5
        noise_mixing = np.linalg.cholesky(sigma_k)
        # signal of a size similar to the noise
        patterns = 0.3 * rng.normal(size=(n_cond, n_channel))
        true_rdm = calc_rdm(
            Dataset(patterns, obs_descriptors={'stim': np.arange(n_cond)}),
            descriptor='stim',
        )
        # measurements are ordered by run, then by condition
        obs_desc = {
            'stim': np.tile(np.arange(n_cond), n_fold),
            'run': np.repeat(np.arange(n_fold), n_cond),
        }
        for method, kwargs in [('crossnobis', {'cv_descriptor': 'run'}), ('euclidean', {})]:
            with self.subTest(method=method):
                # predicted: get_v reads the measure and n_fold from the RDM it is given
                signal_rdm = true_rdm.copy()
                signal_rdm.dissimilarity_measure = method
                signal_rdm.descriptors['n_fold'] = n_fold
                v = get_v(n_cond, sigma_k=sigma_k, rdm=signal_rdm).toarray()
                predicted = 2 / (n_fold * n_channel) * v
                # measured: covariance of the RDMs from n_sim simulated experiments
                estimates = []
                for _ in range(n_sim):
                    noise = noise_mixing @ rng.normal(size=(n_fold, n_cond, n_channel))
                    data = Dataset(
                        np.tile(patterns, (n_fold, 1)) + noise.reshape(-1, n_channel),
                        obs_descriptors=obs_desc,
                    )
                    estimate = calc_rdm(data, method=method, descriptor='stim', **kwargs)
                    estimates.append(estimate.dissimilarities[0])
                measured = np.cov(estimates, rowvar=False)
                rel_error = np.linalg.norm(measured - predicted) / np.linalg.norm(measured)
                self.assertLess(rel_error, 0.12)
