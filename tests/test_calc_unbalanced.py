#!/usr/bin/env python3
# -*- coding: utf-8 -*-
""" tests for calculation of unbalanced RDMs
"""
import unittest
from unittest.mock import patch
import numpy as np
from parameterized import parameterized
from numpy.testing import assert_array_almost_equal, assert_array_equal
from scipy.spatial.distance import pdist, squareform
import rsatoolbox.rdm as rsr
import rsatoolbox as rsa
ALL_METHODS = [
    'euclidean',
    'correlation',
    'mahalanobis',
    'crossnobis',
    'poisson',
    'poisson_cv'
]
NO_CV_METHODS = [
    'euclidean',
    'correlation',
    'mahalanobis',
    'poisson',
]


class TestCalcUnbalancedRDM(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        measurements = self.rng.random((20, 5))
        measurements_deterministic = np.array([
            [0.11, 0.12, 0.21, 0.22, 0.30, 0.31],
            [0.13, 0.14, 0.24, 0.21, 0.29, 0.28],
            [0.10, 0.11, 0.24, 0.25, 0.32, 0.33],
        ]).T
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5,
                                      0, 0, 1, 1, 2, 2, 2, 3, 4, 5]),
                   'fold': np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                     1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
                   }
        obs_balanced = {'conds': np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4,
                                           0, 0, 1, 1, 2, 2, 3, 3, 4, 4]),
                        'fold': np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                          1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
                        }
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        self.test_data = rsa.data.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des
        )
        self.test_data_balanced = rsa.data.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_balanced,
            channel_descriptors=chn_des
        )
        self.test_data_deterministic = rsa.data.Dataset(
            measurements=measurements_deterministic,
            descriptors=des,
            obs_descriptors=dict(
                conds=np.array([0, 0, 1, 1, 2, 2]),
            ),
            channel_descriptors=dict(feats=['v1', 'v2', 'v3'])
        )

    def test_calc_euclid_nconds(self):
        d = self.test_data
        rdm = rsr.calc_rdm_unbalanced(
            [d, d], descriptor='conds',
            method='euclidean')
        assert rdm.n_cond == 6
        assert rdm.n_rdm == 2

    @patch('rsatoolbox.rdm.calc._parse_input')
    def test_calc_euclid_as_scipy(self, _parse_input):
        from rsatoolbox.rdm import calc_rdm_unbalanced
        data = rsa.data.Dataset(
            self.rng.random((6, 5)),
            descriptors={'session': 0, 'subj': 0},
            obs_descriptors={'conds': [0, 1, 2, 3, 4, 5]}
        )
        rdm_expected = pdist(data.measurements) ** 2 / 5
        rdms = calc_rdm_unbalanced(
            data,
            descriptor='conds',
            method='euclidean'
        )
        self.assertIsNone(
            assert_array_almost_equal(
                rdm_expected,
                rdms.dissimilarities.flatten()
            )
        )

    @patch('rsatoolbox.rdm.calc._parse_input')
    def test_calc_correlation(self, _parse_input):
        from rsatoolbox.rdm import calc_rdm_unbalanced
        data = rsa.data.Dataset(
            self.rng.random((6, 5)),
            descriptors={'session': 0, 'subj': 0},
            obs_descriptors={'conds': [0, 1, 2, 3, 4, 5]}
        )
        rdm_expected = 1 - np.corrcoef(data.measurements)
        rdme = rsr.RDMs(
            dissimilarities=np.array([rdm_expected]),
            dissimilarity_measure='correlation',
            descriptors=data.descriptors)
        rdm = calc_rdm_unbalanced(
            data,
            descriptor='conds',
            method='correlation'
        )
        self.assertIsNone(
            assert_array_almost_equal(
                rdme.dissimilarities.flatten(),
                rdm.dissimilarities.flatten()
            )
        )

    def test_calc_list_descriptors(self):
        rdm = rsr.calc_rdm_unbalanced(
            [self.test_data, self.test_data, self.test_data],
            descriptor='conds',
            method='euclidean')
        assert np.all(rdm.rdm_descriptors['subj'] == np.array([0, 0, 0]))

    def test_calc_mahalanobis(self):
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data, descriptor='conds',
            method='mahalanobis')
        assert rdm.n_cond == 6
        rdm_bal = rsr.calc_rdm_unbalanced(
            self.test_data_balanced, descriptor='conds',
            method='mahalanobis')
        rdm_check = rsr.calc_rdm(
            self.test_data_balanced, descriptor='conds',
            method='mahalanobis')
        assert_array_almost_equal(
            rdm_bal.dissimilarities.flatten(),
            rdm_check.dissimilarities.flatten()
        )

    def test_calc_mahalanobis_noise_eye(self):
        noise = np.eye(5)
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data, descriptor='conds',
            method='mahalanobis',
            noise=noise)
        rdm_euc = rsr.calc_rdm_unbalanced(
            self.test_data, descriptor='conds',
            method='euclidean')
        assert_array_almost_equal(
            rdm.dissimilarities.flatten(),
            rdm_euc.dissimilarities.flatten()
        )
        rdm_bal = rsr.calc_rdm_unbalanced(
            self.test_data_balanced, descriptor='conds',
            method='mahalanobis',
            noise=noise)
        rdm_check = rsr.calc_rdm(
            self.test_data_balanced, descriptor='conds',
            method='euclidean')
        assert_array_almost_equal(
            rdm_bal.dissimilarities.flatten(),
            rdm_check.dissimilarities.flatten()
        )

    def test_calc_mahalanobis_noise(self):
        noise = self.rng.random((10, 5))
        noise = np.matmul(noise.T, noise)
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data, descriptor='conds',
            method='mahalanobis',
            noise=noise)
        assert rdm.n_cond == 6
        rdm_bal = rsr.calc_rdm_unbalanced(
            self.test_data_balanced, descriptor='conds',
            method='mahalanobis',
            noise=noise)
        rdm_check = rsr.calc_rdm(
            self.test_data_balanced, descriptor='conds',
            method='mahalanobis',
            noise=noise)
        assert_array_almost_equal(
            rdm_bal.dissimilarities.flatten(),
            rdm_check.dissimilarities.flatten()
        )

    def test_calc_crossnobis(self):
        rdm = rsr.calc_rdm_unbalanced(self.test_data,
                                      descriptor='conds',
                                      cv_descriptor='fold',
                                      method='crossnobis')
        assert rdm.n_cond == 6
        rdm_bal = rsr.calc_rdm_unbalanced(
            self.test_data_balanced,
            descriptor='conds',
            cv_descriptor='fold',
            method='crossnobis')
        rdm_check = rsr.calc_rdm(
            self.test_data_balanced,
            descriptor='conds',
            cv_descriptor='fold',
            method='crossnobis')
        assert_array_almost_equal(
            rdm_bal.dissimilarities.flatten(),
            rdm_check.dissimilarities.flatten()
        )

    def test_calc_crossnobis_no_descriptor(self):
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data,
            descriptor='conds',
            method='crossnobis')
        assert rdm.n_cond == 6

    def test_calc_crossnobis_noise(self):
        noise = self.rng.random((10, 5))
        noise = np.matmul(noise.T, noise)
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data,
            descriptor='conds', cv_descriptor='fold',
            noise=noise,
            method='crossnobis')
        assert rdm.n_cond == 6
        rdm_bal = rsr.calc_rdm_unbalanced(
            self.test_data_balanced, descriptor='conds',
            cv_descriptor='fold',
            noise=noise,
            method='crossnobis')
        rdm_check = rsr.calc_rdm(
            self.test_data_balanced, descriptor='conds',
            cv_descriptor='fold',
            noise=noise,
            method='crossnobis')
        assert_array_almost_equal(
            rdm_bal.dissimilarities.flatten(),
            rdm_check.dissimilarities.flatten()
        )

    def test_calc_unbalanced_noise_list_raises(self):
        """Unbalanced doesn't support per-fold noise yet,
        throw an error early to warn the user.
        """
        with self.assertRaises(NotImplementedError):
            rsr.calc_rdm_unbalanced(
                self.test_data,
                descriptor='conds', cv_descriptor='fold',
                noise=[np.eye(5), np.eye(5)],
                method='crossnobis')

    def test_calc_unbalanced_per_dataset_noise_list(self):
        """Passing a list of noise vars is fine if running
        on a stack of datasets.
        """
        d = self.test_data
        rdm = rsr.calc_rdm_unbalanced(
            [d, d],
            descriptor='conds', cv_descriptor='fold',
            noise=[np.eye(5), np.eye(5)],
            method='crossnobis')
        assert rdm.n_rdm == 2

    def test_calc_poisson(self):
        """ for the poisson-KL the dissimilarities differ! This is explained
        in more detail in the demo on this computation"""
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data,
            descriptor='conds',
            method='poisson'
        )
        assert rdm.n_cond == 6

    def test_calc_poisson_extreme_pairs(self):
        """Check the dissimilarities computed with the 'poisson' method

        The closest pair should be that between the condition 1 and itself
        The furthest pair should be that between condition 1 and condition 3
        """
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data_deterministic,
            descriptor='conds',
            method='poisson'
        )
        rdm_array = squareform(rdm.get_vectors()[0, :])
        closest_pair_index = np.argmin(rdm_array)
        furthest_pair_index = np.argmax(rdm_array)
        self.assertEqual(closest_pair_index, 0)
        self.assertEqual(furthest_pair_index, 2)

    def test_calc_poisson_object(self):
        """Priors set with a Poisson object give the same RDM as the deprecated
        separate arguments, and are kept as descriptors"""
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        from rsatoolbox.rdm.measures import Poisson
        with self.assertWarns(DeprecationWarning):
            old = calc_rdm_unbalanced(self.test_data, descriptor='conds', method='poisson',
                                      prior_lambda=2, prior_weight=0.5)
        new = calc_rdm_unbalanced(self.test_data, descriptor='conds',
                                  method=Poisson(prior_lambda=2, prior_weight=0.5))
        assert_array_almost_equal(old.dissimilarities, new.dissimilarities)
        self.assertEqual(new.dissimilarity_measure, 'poisson')
        self.assertEqual(new.descriptors['prior_lambda'], 2)
        self.assertEqual(new.descriptors['prior_weight'], 0.5)

    def test_calc_cv_descriptor_recorded(self):
        """With crossvalidation, the RDMs record the name of the crossvalidation
        descriptor and the number of folds; without, they record neither"""
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        crossvalidated = calc_rdm_unbalanced(
            self.test_data, method='crossnobis', descriptor='conds', cv_descriptor='fold')
        self.assertEqual(crossvalidated.descriptors['cv_descriptor'], 'fold')
        self.assertEqual(crossvalidated.descriptors['n_fold'], 2)
        plain = calc_rdm_unbalanced(self.test_data, method='euclidean', descriptor='conds')
        self.assertNotIn('cv_descriptor', plain.descriptors)
        self.assertNotIn('n_fold', plain.descriptors)

    def test_calc_labels(self):
        """The RDMs are labelled with the name of the method"""
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        for method in ALL_METHODS:
            with self.subTest(method=method):
                rdm = calc_rdm_unbalanced(self.test_data, method=method, descriptor='conds',
                                          cv_descriptor='fold', noise=np.eye(5))
                self.assertEqual(rdm.dissimilarity_measure, method)

    def test_calc_poisson_cv(self):
        rdm = rsr.calc_rdm_unbalanced(
            self.test_data,
            descriptor='conds',
            cv_descriptor='fold',
            method='poisson_cv')
        assert rdm.n_cond == 6

    @parameterized.expand(NO_CV_METHODS)
    def test_calc_single_ds_passes_on_descriptors(self, method):
        """Calc_rdm() should use dataset descriptors as rdm
        descriptors on the resulting RDMs; as well as
        observation descriptors that have unique values
        for the used patterns as pattern descriptors.
        """
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        rdms = calc_rdm_unbalanced(self.test_data, method=method)
        self.assertEqual(rdms.rdm_descriptors.get('session'), [0])
        self.assertEqual(rdms.rdm_descriptors.get('subj'), [0])
        assert_array_equal(
            rdms.pattern_descriptors['conds'],
            self.test_data.obs_descriptors['conds']
        )
        assert_array_equal(
            rdms.pattern_descriptors['fold'],
            self.test_data.obs_descriptors['fold']
        )

    @parameterized.expand(ALL_METHODS)
    def test_calc_wdesc_single_ds_passes_on_descriptors(self, method):
        """When using a target observation descriptor;
        Calc_rdm() should use observation descriptors
        that have unique values for the used patterns as
        pattern descriptors.
        """
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        kwargs = dict(method=method, descriptor='conds')
        if method in ('crossnobis', 'poisson_cv'):
            kwargs['cv_descriptor'] = 'fold'
        self.test_data.obs_descriptors['foo'] = np.array([
            10, 10, 11, 11, 12, 12, 12, 13, 14, 15,
            10, 10, 11, 11, 12, 12, 12, 13, 14, 15
        ])
        rdms = calc_rdm_unbalanced(self.test_data, **kwargs)
        self.assertEqual(rdms.rdm_descriptors.get('session'), [0])
        self.assertEqual(rdms.rdm_descriptors.get('subj'), [0])
        assert_array_equal(
            rdms.pattern_descriptors['conds'],
            np.array([0, 1, 2, 3, 4, 5])
        )
        assert_array_equal(
            rdms.pattern_descriptors['foo'],
            np.array([10, 11, 12, 13, 14, 15])
        )

    @parameterized.expand(NO_CV_METHODS)
    def test_calc_multi_ds_passes_on_descriptors(self, method):
        """When passing multiple Datasets to calc_rdm,
        it should use the individual dataset descriptors
        as rdm descriptors.
        """
        from rsatoolbox.rdm.calc_unbalanced import calc_rdm_unbalanced
        rdms = calc_rdm_unbalanced(
            self.test_data.split_channel(by='rois'),
            method=method
        )
        assert_array_equal(
            rdms.rdm_descriptors['session'],
            [0, 0, 0]
        )
        assert_array_equal(
            rdms.rdm_descriptors['subj'],
            [0, 0, 0]
        )
        assert_array_equal(
            rdms.rdm_descriptors['rois'],
            np.array(['V1', 'IT', 'V4'])
        )
        assert_array_equal(
            rdms.pattern_descriptors['conds'],
            self.test_data.obs_descriptors['conds']
        )

    def test_c_contiguous(self):
        # check that C-contiguous and F-contiguous arrays give the same result
        a = self.test_data
        b = self.test_data.copy()
        a.measurements = np.require(a.measurements, dtype=np.float64, requirements=['C_CONTIGUOUS'] )
        b.measurements = np.require(b.measurements, dtype=np.float64, requirements=['F_CONTIGUOUS'] )
        for method in ALL_METHODS:
            rdm_a = rsr.calc_rdm_unbalanced(a, descriptor='conds', method=method)
            rdm_b = rsr.calc_rdm_unbalanced(b, descriptor='conds', method=method)
            assert_array_almost_equal(
                rdm_a.dissimilarities.flatten(),
                rdm_b.dissimilarities.flatten()
            )