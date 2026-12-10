"""Tests for crossvalidated Poisson RDMs and their V (get_v_poisson)

The crossvalidated Poisson distance between conditions i and j, for test fold m, is

    (r_i^m - r_j^m)^T (log t_i^m - log t_j^m) / n_channel

with r the regularized rates of the test fold and t those of all other folds,
averaged over the folds. A rate x is regularized as
(x + prior_lambda * prior_weight) / (1 + prior_weight).

get_v_poisson gives the covariance of these distances from a first-order expansion
of the logarithm (note "A leading-order formula for the covariance of
cross-validated Poisson distances", 2026). The Monte Carlo tests simulate many
datasets of Poisson counts, compute the distances with `_poisson_cv_rdms`, a
vectorized copy of the estimator that test_matches_calc_rdm checks against
calc_rdm, and compare their sample covariance with get_v_poisson at the true rates.
"""
from unittest import TestCase
import warnings
import numpy as np
from numpy.testing import assert_allclose


def _poisson_cv_rdms(counts, prior_lambda=1.0, prior_weight=0.1):
    """Crossvalidated Poisson RDM vectors for simulated counts

    counts: n_sim x n_fold x n_per_fold x n_cond x n_channel
    returns: n_sim x n_pair, pairs in the order of the RDM vectors
    """
    n_fold, n_cond, n_channel = counts.shape[1], counts.shape[3], counts.shape[4]
    fold_means = counts.mean(axis=2)
    train = (fold_means.sum(axis=1, keepdims=True) - fold_means) / (n_fold - 1)

    def regularize(x):
        return (x + prior_lambda * prior_weight) / (1 + prior_weight)

    test, log_train = regularize(fold_means), np.log(regularize(train))
    i, j = np.triu_indices(n_cond, 1)
    per_fold = np.sum((test[..., i, :] - test[..., j, :])
                      * (log_train[..., i, :] - log_train[..., j, :]), axis=-1)
    return per_fold.mean(axis=1) / n_channel


def _dataset(measurements, labels=None):
    """Dataset from measurements of shape n_fold x n_per_fold x n_cond x n_channel"""
    from rsatoolbox.data import Dataset
    n_fold, n_per_fold, n_cond, n_channel = measurements.shape
    if labels is None:
        labels = np.arange(n_cond)
    return Dataset(measurements.reshape(-1, n_channel), obs_descriptors={
        'stim': np.tile(labels, n_fold * n_per_fold),
        'fold': np.repeat(np.arange(n_fold), n_per_fold * n_cond)})


def _drop(data, keep):
    """The observations of data where keep is True"""
    from rsatoolbox.data import Dataset
    return Dataset(data.measurements[keep], obs_descriptors={
        key: np.asarray(value)[keep] for key, value in data.obs_descriptors.items()})


def _relative_error(sampled, predicted):
    return np.linalg.norm(sampled - predicted) / np.linalg.norm(sampled)


class TestCalcPoissonCV(TestCase):

    def test_matches_calc_rdm(self):
        """calc_rdm(method='poisson_cv') averages over all folds and takes the log
        of the training folds, as _poisson_cv_rdms does, in label order, and
        records the number of folds"""
        from rsatoolbox.rdm import calc_rdm, PoissonCV
        rng = np.random.default_rng(0)
        counts = rng.poisson(5, size=(1, 3, 2, 4, 6)).astype(float)
        labels = np.array(['d', 'b', 'a', 'c'])  # unsorted, to check the order
        measure = PoissonCV(prior_lambda=2, prior_weight=0.5)
        rdm = calc_rdm(_dataset(counts[0], labels), method=measure,
                       descriptor='stim', cv_descriptor='fold')
        order = np.argsort(labels)
        expected = _poisson_cv_rdms(counts[..., order, :], 2, 0.5)
        assert_allclose(rdm.dissimilarities, expected)
        self.assertEqual(list(rdm.pattern_descriptors['stim']), ['a', 'b', 'c', 'd'])
        self.assertEqual(rdm.descriptors['n_fold'], 3)

    def test_uses_every_fold(self):
        """Changing the data of the first fold changes the RDM"""
        from rsatoolbox.rdm import calc_rdm
        rng = np.random.default_rng(1)
        counts = rng.poisson(5, size=(3, 1, 4, 6)).astype(float)
        before = calc_rdm(_dataset(counts), method='poisson_cv', descriptor='stim',
                          cv_descriptor='fold')
        counts[0] = rng.poisson(5, size=(1, 4, 6))
        after = calc_rdm(_dataset(counts), method='poisson_cv', descriptor='stim',
                         cv_descriptor='fold')
        self.assertFalse(np.allclose(before.dissimilarities, after.dissimilarities))


    def test_default_folds_many_repeats(self):
        """The default folds give the same result as the folds passed explicitly

        Without a cv_descriptor, the folds are generated: the first measurement
        of each condition goes into fold 0, the second into fold 1, and so on.

        Here there are 11 measurements per condition, so the folds run up to 10,
        and the condition labels are single characters ('A', 'B', 'C'). The
        fold numbers must not be cut down to the length of the labels: fold 10
        would then become fold 1, and two measurements would be merged into
        one fold. With correct folds, the RDM and V equal those computed with
        the explicit 'fold' descriptor, and the RDM records 11 folds.
        """
        from rsatoolbox.rdm import calc_rdm, get_v_poisson
        rng = np.random.default_rng(9)
        # 11 folds x 1 measurement per fold x 3 conditions x 4 channels
        counts = rng.poisson(20, size=(11, 1, 3, 4)).astype(float)
        data = _dataset(
            counts,
            labels=np.array(['A', 'B', 'C']),
        )
        default = calc_rdm(data, method='poisson_cv', descriptor='stim')
        explicit = calc_rdm(data, method='poisson_cv', descriptor='stim', cv_descriptor='fold')
        assert_allclose(default.dissimilarities, explicit.dissimilarities)
        self.assertEqual(default.descriptors['n_fold'], 11)
        assert_allclose(get_v_poisson(data, 'stim').toarray(),
                        get_v_poisson(data, 'stim', 'fold').toarray())


class TestGetVPoisson(TestCase):

    def _simulate(self, rates, n_fold, n_per_fold, n_sim, seed, measure, dispersion=1):
        """Sample covariance of the distances of n_sim simulated datasets, V at
        the true rates for Poisson counts, and the simulated counts

        dispersion > 1 gives counts with variance dispersion * mean."""
        from rsatoolbox.rdm import get_v_poisson
        rng = np.random.default_rng(seed)
        shape = (n_sim, n_fold, n_per_fold) + rates.shape
        counts = dispersion * rng.poisson(rates / dispersion, size=shape)
        sampled = np.cov(_poisson_cv_rdms(counts, measure.prior_lambda,
                                          measure.prior_weight).T)
        # V at the true rates: get_v_poisson of noise-free data with Poisson noise
        exact = np.broadcast_to(rates, (n_fold, n_per_fold) + rates.shape)
        predicted = get_v_poisson(_dataset(exact), 'stim', 'fold', method=measure,
                                  noise='poisson').toarray()
        return sampled, predicted, counts

    def test_matches_simulated_covariance(self):
        """The sampled covariance of the distances matches get_v_poisson

        4 conditions, 5 channels, 3 folds, rates between 75 and 300 counts per
        measurement, so the expected training count averages about 300 as in the
        note. Condition 1 repeats the rates of condition 0, so pair (0, 1) is a
        true null. With 40000 simulated datasets, the relative (Frobenius) error
        was 0.5-2.6% over 20 seeds; without the cross terms X of the derivation
        it was 47-49%. At these counts the signal-independent term is small
        (leaving it out raised the error to only 0.8-3.2%), so this test does
        not check it; test_null_variance does, as a null distance has no signal
        term.
        """
        from rsatoolbox.rdm import PoissonCV
        rng = np.random.default_rng(0)
        rates = rng.uniform(0.5, 2, size=(4, 5)) * 150
        rates[1] = rates[0]
        sampled, predicted, _ = self._simulate(rates, 3, 1, 40000, 1, PoissonCV())
        self.assertLess(_relative_error(sampled, predicted), 0.04)

    def test_null_variance(self):
        """Without a prior, the variance of a null distance is 8 / (M (M - 1) P)
        for one count per condition and fold, whatever the rates (note, section 2.2,
        with T = 1). Over 20 seeds, the sampled variance was 0.98-1.02 times this."""
        from rsatoolbox.rdm import PoissonCV
        rng = np.random.default_rng(2)
        rates = rng.uniform(0.5, 2, size=(4, 5)) * 150
        rates[1] = rates[0]
        measure = PoissonCV(prior_weight=0)
        sampled, predicted, _ = self._simulate(rates, 3, 1, 40000, 3, measure)
        expected = 8 / (3 * 2 * 5)
        self.assertAlmostEqual(predicted[0, 0], expected)
        self.assertAlmostEqual(sampled[0, 0] / expected, 1, delta=0.04)

    def test_empirical_noise(self):
        """With overdispersed counts (variance twice the mean), V from the
        measured variance matches the simulation, and the Poisson V does not

        10 measurements per fold let the noise be estimated within folds. The
        empirical V is averaged over 200 simulated datasets. Over 10 seeds its
        relative error was 2-5%, that of the Poisson V 42-57%.
        """
        from rsatoolbox.rdm import PoissonCV, get_v_poisson
        rng = np.random.default_rng(4)
        rates = rng.uniform(0.5, 2, size=(4, 5)) * 15
        measure = PoissonCV()
        sampled, _, counts = self._simulate(rates, 3, 10, 20000, 5, measure, dispersion=2)
        empirical = np.mean([
            get_v_poisson(_dataset(c), 'stim', 'fold', method=measure,
                          noise='empirical').toarray()
            for c in counts[:200]], axis=0)
        poisson = get_v_poisson(_dataset(counts[0]), 'stim', 'fold', method=measure).toarray()
        self.assertLess(_relative_error(sampled, empirical), 0.08)
        self.assertGreater(_relative_error(sampled, poisson), 0.3)

    def test_empirical_noise_one_measurement(self):
        """With one measurement per fold, the noise is estimated from the
        spread of the fold means"""
        from rsatoolbox.rdm import get_v_poisson
        rng = np.random.default_rng(6)
        counts = rng.poisson(20, size=(3, 1, 4, 5)).astype(float)
        v = get_v_poisson(_dataset(counts), 'stim', 'fold', noise='empirical').toarray()
        self.assertEqual(v.shape, (6, 6))
        self.assertTrue(np.all(np.isfinite(v)))
        assert_allclose(v, v.T)

    def test_framed(self):
        """Frame patterns get no noise: the 0-c pair has a zero row, and a framed
        Poisson RDM compared with itself using this V gives 1"""
        from rsatoolbox.rdm import calc_rdm, compare, get_v_poisson
        rng = np.random.default_rng(7)
        counts = rng.poisson(rng.uniform(10, 40, size=(6, 8)), size=(3, 2, 6, 8)).astype(float)
        framed = _dataset(counts).frame('stim')
        rdm = calc_rdm(framed, method='poisson_cv', descriptor='stim', cv_descriptor='fold')
        v = get_v_poisson(framed, 'stim', 'fold').toarray()
        is_frame = np.asarray(rdm.pattern_descriptors['framing']) != 'original'
        i, j = np.triu_indices(rdm.n_cond, 1)
        frame_pair = is_frame[i] & is_frame[j]
        assert_allclose(v[frame_pair], 0)
        kept = ~frame_pair
        self.assertGreater(np.linalg.eigvalsh(v[np.ix_(kept, kept)]).min(), 0)
        for method in ['cosine_cov', 'corr_cov']:
            assert_allclose(compare(rdm, rdm, method=method, v=v), 1)

    def test_framed_empirical(self):
        """Framing adds one observation per fold, which must not change how the
        noise of the measured conditions is estimated"""
        from rsatoolbox.rdm import get_v_poisson
        rng = np.random.default_rng(10)
        data = _dataset(rng.poisson(20, size=(2, 5, 4, 6)).astype(float))
        framed = data.frame('stim')
        plain = get_v_poisson(data, 'stim', 'fold', noise='empirical').toarray()
        v = get_v_poisson(framed, 'stim', 'fold', noise='empirical').toarray()
        # the frame labels sort after the stimuli, so the stimulus pairs come
        # first in each row of the RDM: select them by their conditions
        i, j = np.triu_indices(6, 1)
        original = (i < 4) & (j < 4)
        assert_allclose(v[np.ix_(original, original)], plain)

    def test_mixed_framing_raises(self):
        """A condition that mixes measured observations and frame patterns raises"""
        from rsatoolbox.rdm import get_v_poisson
        rng = np.random.default_rng(11)
        framed = _dataset(rng.poisson(20, size=(2, 1, 4, 6)).astype(float)).frame('stim')
        with self.assertRaises(ValueError):
            get_v_poisson(framed, 'fold', 'stim')

    def test_invalid_input(self):
        """Wrong measures, noise models, missing conditions, negative counts and
        zero rates without a prior raise"""
        from rsatoolbox.rdm import Crossnobis, PoissonCV, get_v_poisson
        counts = np.full((3, 1, 3, 4), 5.)
        cases = {
            'measure': dict(method=Crossnobis()),
            'noise model': dict(noise='gaussian'),
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                get_v_poisson(_dataset(counts), 'stim', 'fold', **kwargs)
        data = _dataset(counts)
        missing = ~((np.asarray(data.obs_descriptors['fold']) == 0)
                    & (np.asarray(data.obs_descriptors['stim']) == 0))
        with self.subTest('missing condition'), self.assertRaises(ValueError):
            get_v_poisson(_drop(data, missing), 'stim', 'fold')
        negative = counts.copy()
        negative[0, 0, 0, 0] = -1
        with self.subTest('negative counts'), self.assertRaises(ValueError):
            get_v_poisson(_dataset(negative), 'stim', 'fold')
        zero = counts.copy()
        zero[:, :, 0] = 0
        with self.subTest('zero rate'), self.assertRaises(ValueError):
            get_v_poisson(_dataset(zero), 'stim', 'fold', method=PoissonCV(prior_weight=0))
        # with two folds, a zero count in one fold is the training rate of the other
        two_folds = np.full((2, 1, 3, 4), 5.)
        two_folds[0, 0, 0, 0] = 0
        with self.subTest('zero training rate'), self.assertRaises(ValueError):
            get_v_poisson(_dataset(two_folds), 'stim', 'fold', method=PoissonCV(prior_weight=0))
        nan = counts.copy()
        nan[0, 0, 0, 0] = np.nan
        with self.subTest('nan'), self.assertRaises(ValueError):
            get_v_poisson(_dataset(nan), 'stim', 'fold')

    def test_unequal_folds_warn(self):
        from rsatoolbox.rdm import get_v_poisson
        rng = np.random.default_rng(8)
        data = _dataset(rng.poisson(10, size=(3, 2, 3, 4)).astype(float))
        # drop the first measurement of every condition in fold 0
        data = _drop(data, np.arange(data.n_obs) >= 3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            get_v_poisson(data, 'stim', 'fold')
        self.assertTrue(any('same number of measurements' in str(w.message) for w in caught))
