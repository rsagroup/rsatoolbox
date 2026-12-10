"""Tests for the model fitters in rsatoolbox.model.fitter
"""
from unittest import TestCase
import warnings
import numpy as np
from numpy.testing import assert_array_almost_equal


class TestFitter(TestCase):

    def test_regress_and_optimize_agree_with_sigma_k(self):
        """fit_regress and fit_optimize find the same weights with a sigma_k

        Both fit the weights of a weighted model by maximizing the whitened
        correlation (corr_cov) between its prediction and the data RDMs.
        fit_regress solves this directly; fit_optimize searches numerically
        from random starting points. Given the same sigma_k, they must find
        the same weights, up to the precision of the search.

        The data are a 0.7/0.3 mix of two model RDMs plus noise, with 6
        conditions. sigma_k has unequal variances and correlated noise between
        neighbouring conditions, which shifts the best weights clearly away
        from those for the default sigma_k.
        """
        from rsatoolbox.model.fitter import fit_optimize, fit_regress
        from rsatoolbox.model.model import ModelWeighted
        from rsatoolbox.rdm.rdms import RDMs
        rng = np.random.default_rng(0)
        models = RDMs(rng.random((2, 15)))
        data = RDMs(np.array([0.7, 0.3]) @ models.dissimilarities
                    + 0.3 * rng.random((3, 15)))
        sigma_k = np.diag([1, 2, .5, 1, 3, 1]) + 0.3 * (np.eye(6, k=1) + np.eye(6, k=-1))
        model = ModelWeighted('weighted', models)
        assert_array_almost_equal(
            fit_regress(model, data, method='corr_cov', sigma_k=sigma_k),
            fit_optimize(model, data, method='corr_cov', sigma_k=sigma_k),
            decimal=2)

    def test_optimize_with_sigma_k_without_warning(self):
        """Fitting with a sigma_k emits no warning

        fit_optimize compares the prediction with the data at every step of
        its search, so a warning in that comparison would reach the user many
        times, without the user having chosen anything that causes it.
        Should compare's sigma_k argument be deprecated, the fitters would
        need to compute V themselves and pass it to compare, for this test to
        keep passing.
        """
        from rsatoolbox.model.fitter import fit_optimize
        from rsatoolbox.model.model import ModelWeighted
        from rsatoolbox.rdm.rdms import RDMs
        rng = np.random.default_rng(0)
        model = ModelWeighted('weighted', RDMs(rng.random((2, 15))))
        data = RDMs(rng.random((3, 15)))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            fit_optimize(model, data, method='corr_cov', sigma_k=np.eye(6))

    def test_sigma_k_with_pattern_selection(self):
        """sigma_k has a row and column per pattern and can't follow a selection of
        patterns (as in crossvalidation or a pattern bootstrap), so the fitters refuse
        the combination"""
        from rsatoolbox.model.fitter import (
            fit_select, fit_optimize, fit_optimize_positive,
            fit_interpolate, fit_regress, fit_regress_nn)
        from rsatoolbox.model.model import ModelWeighted
        from rsatoolbox.rdm.rdms import RDMs
        rng = np.random.default_rng(0)
        model = ModelWeighted('m', RDMs(rng.random((2, 15))))
        data = RDMs(rng.random((1, 15))).subsample_pattern('index', [0, 1, 2, 3])
        for fitter in [fit_select, fit_optimize, fit_optimize_positive,
                       fit_interpolate, fit_regress, fit_regress_nn]:
            with self.subTest(fitter.__name__):
                with self.assertRaisesRegex(ValueError, 'sigma_k'):
                    fitter(model, data, method='corr_cov', sigma_k=np.eye(6),
                           pattern_idx=[0, 1, 2, 3], pattern_descriptor='index')
