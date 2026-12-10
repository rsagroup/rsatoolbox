""" tests for calculation of RDMs
"""
import unittest
from unittest.mock import Mock, patch
from copy import deepcopy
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
    'poisson_cv',
]
NO_CV_METHODS = [
    'euclidean',
    'correlation',
    'mahalanobis',
    'poisson',
]


class TestCalcRDM(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        measurements = self.rng.random((20, 5))
        measurements_deterministic = np.array(
            [
                [0.11, 0.12, 0.21, 0.22, 0.30, 0.31],
                [0.13, 0.14, 0.24, 0.21, 0.29, 0.28],
                [0.10, 0.11, 0.24, 0.25, 0.32, 0.33],
            ]
        ).T
        des = {'session': 0, 'subj': 0}
        obs_des = {
            'conds': np.array(
                [0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 0, 0, 1, 1, 2, 2, 2, 3, 4, 5]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        self.obs_balanced = {
            'conds': np.array(
                [4, 4, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        self.test_data = rsa.data.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des,
        )
        self.test_data_balanced = rsa.data.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=self.obs_balanced,
            channel_descriptors=chn_des,
        )
        self.test_data_deterministic = rsa.data.Dataset(
            measurements=measurements_deterministic,
            descriptors=des,
            obs_descriptors=dict(
                conds=np.array([0, 0, 1, 1, 2, 2]),
            ),
            channel_descriptors=dict(feats=['v1', 'v2', 'v3']),
        )

    def test_calc_euclidean_nconds(self):
        d = self.test_data
        rdm = rsr.calc_rdm([d, d], descriptor='conds', method='euclidean')
        assert rdm.n_cond == 6

    def test_parse_input(self):
        from rsatoolbox.rdm.calc import _parse_input
        data = Mock()
        data.descriptors = {'session': 0, 'subj': 0}
        data.measurements = self.rng.random((6, 5))
        measurements, desc = _parse_input(data, None)
        self.assertIsNone(desc)
        self.assertTrue(np.all(data.measurements == measurements))

    def test_parse_input_remove_mean(self):
        from rsatoolbox.rdm.calc import _parse_input
        data = Mock()
        data.descriptors = {'session': 0, 'subj': 0}
        data.measurements = self.rng.random((6, 5))
        measurements, desc = _parse_input(data, None, remove_mean=True)
        self.assertIsNone(desc)
        assert_array_almost_equal(
            data.measurements - np.mean(data.measurements, axis=1, keepdims=True),
            measurements)

    @patch('rsatoolbox.rdm.calc._parse_input')
    def test_calc_euclidean_as_scipy(self, _parse_input):
        from rsatoolbox.rdm import calc_rdm
        data = Mock()
        data.descriptors = {'session': 0, 'subj': 0}
        data.obs_descriptors = dict(conds=np.arange(6))
        data.channel_descriptors = dict()
        data.measurements = self.rng.random((6, 5))
        desc = [0, 1, 2, 3, 4, 5]
        _parse_input.return_value = (data.measurements, desc)
        rdm_expected = pdist(data.measurements) ** 2 / 5
        rdms = calc_rdm(data, descriptor='conds', method='euclidean')
        assert_array_almost_equal(
            rdm_expected, rdms.dissimilarities.flatten())

    @patch('rsatoolbox.rdm.calc._parse_input')
    def test_calc_correlation(self, _parse_input):
        from rsatoolbox.rdm import calc_rdm
        data = Mock()
        data.descriptors = {'session': 0, 'subj': 0}
        data.obs_descriptors = dict(conds=np.arange(6))
        data.channel_descriptors = dict()
        data.measurements = self.rng.random((6, 5))
        desc = [0, 1, 2, 3, 4, 5]
        _parse_input.return_value = (
            data.measurements-np.mean(data.measurements, axis=1, keepdims=True),
            desc)
        rdm_expected = 1 - np.corrcoef(data.measurements)
        rdme = rsr.RDMs(
            dissimilarities=np.array([rdm_expected]),
            dissimilarity_measure='correlation',
            descriptors=data.descriptors,
        )
        rdm = calc_rdm(data, descriptor='conds', method='correlation')
        assert_array_almost_equal(
            rdme.dissimilarities.flatten(), rdm.dissimilarities.flatten()
        )

    def test_calc_list_descriptors(self):
        rdm = rsr.calc_rdm(
            [self.test_data, self.test_data, self.test_data],
            descriptor='conds',
            method='euclidean',
        )
        assert np.all(rdm.rdm_descriptors['subj'] == np.array([0, 0, 0]))

    def test_calc_list_shared_noise(self):
        """A single precision matrix is used for every dataset in a list,
        giving the same RDMs as passing each dataset on its own.
        """
        from rsatoolbox.data import Dataset
        from rsatoolbox.rdm import calc_rdm
        rng = np.random.default_rng(0)
        ds1 = Dataset(rng.standard_normal((4, 3)))
        ds2 = Dataset(rng.standard_normal((4, 3)))
        prec = np.diag([1.0, 2.0, 3.0])
        rdms = calc_rdm([ds1, ds2], method='mahalanobis', noise=prec)
        rdm1 = calc_rdm(ds1, method='mahalanobis', noise=prec)
        rdm2 = calc_rdm(ds2, method='mahalanobis', noise=prec)
        assert_array_almost_equal(rdms.dissimilarities[0], rdm1.dissimilarities[0])
        assert_array_almost_equal(rdms.dissimilarities[1], rdm2.dissimilarities[0])

    def test_calc_mahalanobis(self):
        rdm = rsr.calc_rdm(
            self.test_data,
            descriptor='conds',
            method='mahalanobis'
        )
        assert rdm.n_cond == 6
        noise = np.linalg.inv(np.cov(self.rng.standard_normal((10, 5)).T))
        rdm = rsr.calc_rdm(
            self.test_data,
            descriptor='conds',
            method='mahalanobis',
            noise=noise
        )
        assert rdm.n_cond == 6

    def test_calc_crossnobis(self):
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data, descriptor='conds', cv_descriptor='fold'
        )
        assert rdm.n_cond == 6

    def test_calc_crossnobis_order(self):
        measurements = np.zeros((20, 5))
        measurements[3, 1] = 1
        measurements[13, 1] = 1
        obs_des = {
            'conds': np.array(
                [0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 0, 0, 1, 1, 2, 2, 2, 3, 4, 5]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        zero_data = rsa.data.Dataset(measurements, obs_descriptors=obs_des)
        rdm1 = rsr.calc_rdm(
            zero_data,
            descriptor='conds',
            cv_descriptor='fold',
            method='crossnobis'
        )
        obs_des2 = {
            'conds': np.array(
                [5, 0, 1, 1, 2, 2, 2, 3, 4, 5, 0, 0, 1, 1, 2, 2, 2, 3, 4, 5]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        zero_data2 = rsa.data.Dataset(
            measurements=measurements, obs_descriptors=obs_des2
        )
        rdm2 = rsr.calc_rdm(
            zero_data2,
            descriptor='conds',
            cv_descriptor='fold',
            method='crossnobis'
        )
        np.testing.assert_equal(rdm1.dissimilarities, rdm2.dissimilarities)

    def test_calc_crossnobis_no_descriptors(self):
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data_balanced,
            descriptor='conds'
        )
        assert rdm.n_cond == 5

    def test_calc_crossnobis_noise(self):
        noise = self.rng.standard_normal((10, 5))
        noise = np.matmul(noise.T, noise)
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data_balanced, descriptor='conds', noise=noise
        )
        assert rdm.n_cond == 5

    def test_calc_crossnobis_noise_list(self):
        # generate two positive definite noise matricies
        noise = self.rng.standard_normal((2, 10, 5))
        noise = np.einsum('ijk,ijl->ikl', noise, noise)
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data_balanced,
            cv_descriptor='fold',
            descriptor='conds',
            noise=noise,
        )
        assert rdm.n_cond == 5
        # test with noise list
        noise = [noise[i] for i in range(len(noise))]
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data_balanced,
            cv_descriptor='fold',
            descriptor='conds',
            noise=noise,
        )
        assert rdm.n_cond == 5
        rdm = rsr.calc_rdm_crossnobis(
            self.test_data,
            cv_descriptor='fold',
            descriptor='conds',
            noise=noise
        )
        assert rdm.n_cond == 6

    def test_calc_poisson_6_conditions(self):
        rdm = rsr.calc_rdm(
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
        rdm = rsr.calc_rdm(
            self.test_data_deterministic, descriptor='conds', method='poisson'
        )
        rdm_array = squareform(rdm.get_vectors()[0, :])
        closest_pair_index = np.argmin(rdm_array)
        furthest_pair_index = np.argmax(rdm_array)
        self.assertEqual(closest_pair_index, 0)
        self.assertEqual(furthest_pair_index, 2)

    def test_calc_poisson_cv(self):
        rdm = rsr.calc_rdm(
            self.test_data,
            descriptor='conds',
            cv_descriptor='fold',
            method='poisson_cv',
        )
        assert rdm.n_cond == 6

    def test_calc_poisson_priors(self):
        """Poisson distances with explicit priors, for three two-channel patterns

        With prior_lambda = 1 and prior_weight = 1, the priors turn the measurements
        into simple values (the same in both channels):

            measurement   after priors
            1             1
            2e - 1        e
            2e^2 - 1      e^2

        which gives these distances:

            pair          distance
            (1, e)        e - 1
            (1, e^2)      2(e^2 - 1)
            (e, e^2)      e(e - 1)

        The default priors would give different distances, so the test also checks
        that the priors passed to calc_rdm are used. The RDMs keep 'poisson' as
        their measure and the priors as descriptors.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import Poisson
        e = np.e
        ds = Dataset(np.array([
            [1., 1],
            [2 * e - 1, 2 * e - 1],
            [2 * e**2 - 1, 2 * e**2 - 1]]))
        rdm = calc_rdm(ds, method=Poisson(prior_lambda=1, prior_weight=1))
        assert_array_almost_equal(rdm.dissimilarities, [[e - 1, 2 * (e**2 - 1), e * (e - 1)]])
        self.assertEqual(rdm.dissimilarity_measure, 'poisson')
        self.assertEqual(rdm.descriptors, {'prior_lambda': 1, 'prior_weight': 1})

    def test_calc_method_name_uses_default_parameters(self):
        """Passing the name of a measure gives the same RDM as passing its object
        with the default parameters"""
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import Correlation, Euclidean, Mahalanobis
        from rsatoolbox.rdm.measures import Crossnobis, Minkowski, Poisson, PoissonCV
        for name, measure in [('euclidean', Euclidean()),
                              ('correlation', Correlation()),
                              ('mahalanobis', Mahalanobis()),
                              ('crossnobis', Crossnobis()),
                              ('minkowski', Minkowski()),
                              ('poisson', Poisson()),
                              ('poisson_cv', PoissonCV())]:
            with self.subTest(method=name):
                by_name = calc_rdm(
                    self.test_data, method=name, descriptor='conds', cv_descriptor='fold')
                by_object = calc_rdm(
                    self.test_data, method=measure, descriptor='conds', cv_descriptor='fold')
                assert_array_equal(by_name.dissimilarities, by_object.dissimilarities)

    def test_calc_poisson_cv_priors(self):
        """PoissonCV passes its priors on: the RDM equals that of
        calc_rdm_poisson_cv with the same priors"""
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import PoissonCV
        from rsatoolbox.rdm.calc import calc_rdm_poisson_cv
        rdm = calc_rdm(
            self.test_data,
            method=PoissonCV(prior_lambda=2, prior_weight=0.5),
            descriptor='conds',
            cv_descriptor='fold',
        )
        direct = calc_rdm_poisson_cv(
            self.test_data,
            descriptor='conds',
            prior_lambda=2,
            prior_weight=0.5,
            cv_descriptor='fold',
        )
        assert_array_almost_equal(rdm.dissimilarities, direct.dissimilarities)

    def test_calc_poisson_deprecated_priors(self):
        """The priors as separate arguments still work, with a DeprecationWarning,
        and give the same RDM as Poisson or PoissonCV with those priors"""
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import Poisson, PoissonCV
        for name, measure in [('poisson', Poisson(prior_lambda=2, prior_weight=0.5)),
                              ('poisson_cv', PoissonCV(prior_lambda=2, prior_weight=0.5))]:
            with self.subTest(method=name):
                with self.assertWarns(DeprecationWarning):
                    old = calc_rdm(self.test_data, method=name, descriptor='conds',
                                   cv_descriptor='fold', prior_lambda=2, prior_weight=0.5)
                new = calc_rdm(self.test_data, method=measure, descriptor='conds',
                               cv_descriptor='fold')
                assert_array_almost_equal(old.dissimilarities, new.dissimilarities)

    def test_calc_unknown_method(self):
        """An unknown method name raises a ValueError"""
        from rsatoolbox.rdm.calc import calc_rdm
        with self.assertRaises(ValueError):
            calc_rdm(self.test_data, method='manhattan')

    def test_calc_poisson_priors_given_twice(self):
        """Priors given both in the Poisson object and as separate arguments
        raise a ValueError"""
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import Poisson
        with self.assertRaises(ValueError):
            calc_rdm(self.test_data, method=Poisson(), prior_lambda=2)

    def test_calc_crossnobis_sorting(self):
        """check that sorting the data does not change results
        This catches errors due to mix ups of indices.
        """
        data2 = deepcopy(self.test_data_balanced)
        data2.sort_by('conds')
        rdm1 = rsr.calc_rdm_crossnobis(
            self.test_data_balanced, descriptor='conds', cv_descriptor='fold'
        )
        rdm2 = rsr.calc_rdm_crossnobis(
            data2, descriptor='conds', cv_descriptor='fold')
        assert_array_almost_equal(
            rdm1.dissimilarities,
            rdm2.dissimilarities
        )
        assert_array_equal(
            self.test_data_balanced.obs_descriptors['conds'],
            self.obs_balanced['conds']
        )

    @parameterized.expand(NO_CV_METHODS)
    def test_calc_single_ds_passes_on_descriptors(self, method):
        """Calc_rdm() should use dataset descriptors as rdm
        descriptors on the resulting RDMs; as well as
        observation descriptors that have unique values
        for the used patterns as pattern descriptors.
        """
        from rsatoolbox.rdm.calc import calc_rdm
        rdms = calc_rdm(self.test_data, method=method)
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
        from rsatoolbox.rdm.calc import calc_rdm
        kwargs = dict(method=method, descriptor='conds')
        if method in ('crossnobis', 'poisson_cv'):
            kwargs['cv_descriptor'] = 'fold'
        foo_vals = [10, 10, 11, 11, 12, 12, 12, 13, 14, 15, 10, 10, 11, 11,
                    12, 12, 12, 13, 14, 15]
        self.test_data.obs_descriptors['foo'] = np.array(foo_vals)
        rdms = calc_rdm(self.test_data, **kwargs)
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
        from rsatoolbox.rdm.calc import calc_rdm
        rdms = calc_rdm(
            self.test_data.split_channel(by='rois'),
            method=method
        )
        assert_array_equal(rdms.rdm_descriptors['session'], [0, 0, 0])
        assert_array_equal(rdms.rdm_descriptors['subj'], [0, 0, 0])
        assert_array_equal(
            rdms.rdm_descriptors['rois'],
            np.array(['V1', 'IT', 'V4'])
        )
        assert_array_equal(
            rdms.pattern_descriptors['conds'],
            self.test_data.obs_descriptors['conds']
        )

    def test_calc_with_descriptors_as_list(self):
        """Can the calc methods deal with descriptors
        that are defined as List.
        """
        conds_list = [str(i) for i in self.test_data.obs_descriptors['conds']]
        self.test_data.obs_descriptors['conds'] = conds_list
        rdms = rsr.calc_rdm(
            self.test_data,
            descriptor='conds',
            method='euclidean'
        )
        assert_array_equal(
            rdms.pattern_descriptors['conds'],
            np.unique(self.test_data.obs_descriptors['conds']),
        )

    def test_calc_minkowski(self):
        """Minkowski distances for three patterns with hand-computable values

        The pairwise differences of the patterns (0, 0), (1, 2) and (3, 0) are
        (1, 2), (3, 0) and (2, -2). The test computes the distances for degree 1,
        for the default (degree 2 with the root, i.e. the Euclidean distance) and
        for degree 3 without the root, and compares them with the sums of the
        absolute differences raised to that degree. The RDMs keep 'minkowski' as
        their measure and the parameters as descriptors.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.rdm.measures import Minkowski
        ds = Dataset(np.array([[0., 0], [1, 2], [3, 0]]))
        degree_1 = calc_rdm(ds, method=Minkowski(degree=1))
        default = calc_rdm(ds, method='minkowski')
        degree_3_no_root = calc_rdm(ds, method=Minkowski(degree=3, root=False))
        assert_array_almost_equal(degree_1.dissimilarities, [[3, 3, 4]])
        assert_array_almost_equal(default.dissimilarities, [[np.sqrt(5), 3, np.sqrt(8)]])
        assert_array_almost_equal(degree_3_no_root.dissimilarities, [[9, 27, 16]])
        self.assertEqual(degree_3_no_root.dissimilarity_measure, 'minkowski')
        self.assertEqual(degree_3_no_root.descriptors, {'degree': 3, 'root': False})

    def test_calc_labels(self):
        """The RDMs of each method are labelled with their dissimilarity measure;
        the labels of the Euclidean and Mahalanobis distances say that they are
        squared.
        
        This is to pin the current labels pre #461; not to be taken as a statement 
        on their validity.
        """
        from rsatoolbox.rdm.calc import calc_rdm
        labels = {
            'euclidean': 'squared euclidean',
            'correlation': 'correlation',
            'mahalanobis': 'squared mahalanobis',
            'crossnobis': 'crossnobis',
            'poisson': 'poisson',
            'poisson_cv': 'poisson_cv',
            'minkowski': 'minkowski',
        }
        for method, label in labels.items():
            with self.subTest(method=method):
                rdm = calc_rdm(self.test_data, method=method, descriptor='conds',
                               cv_descriptor='fold', noise=np.eye(5))
                self.assertEqual(rdm.dissimilarity_measure, label)


class TestCalcRDMMovie(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        measurements_time = self.rng.random((20, 5, 15))
        tim_des = {'time': np.linspace(0, 200, 15)}
        des = {'session': 0, 'subj': 0}
        obs_des = {
            'conds': np.array(
                [0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 0, 0, 1, 1, 2, 2, 2, 3, 4, 5]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        obs_balanced = {
            'conds': np.array(
                [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
            ),
            'fold': np.array(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),
        }
        chn_des = {
            'rois': np.array(['sensor' + str(i) for i in [1, 2, 3, 4, 5]])
        }

        self.test_data_time = rsa.data.TemporalDataset(
            measurements=measurements_time,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des,
            time_descriptors=tim_des,
        )
        self.test_data_time_balanced = rsa.data.TemporalDataset(
            measurements=measurements_time,
            descriptors=des,
            obs_descriptors=obs_balanced,
            channel_descriptors=chn_des,
            time_descriptors=tim_des,
        )

    def test_calc_rdm_movie_mahalanobis(self):
        rdm = rsr.calc_rdm_movie(
            self.test_data_time,
            descriptor='conds',
            method='mahalanobis',
            time_descriptor='time',
        )
        assert rdm.n_cond == 6
        assert len([r for r in rdm]) == 15
        assert rdm.rdm_descriptors['time'][0] == 0.0
        assert len(rdm.rdm_descriptors['time']) == 15
        assert rdm.dissimilarity_measure == "mahalanobis"

    def test_calc_rdm_movie_euclidean(self):
        rdm = rsr.calc_rdm_movie(
            self.test_data_time,
            descriptor='conds',
            method='euclidean',
            time_descriptor='time',
        )
        assert rdm.n_cond == 6
        assert len([r for r in rdm]) == 15
        assert rdm.rdm_descriptors['time'][0] == 0.0
        assert rdm.dissimilarity_measure == "euclidean"

    def test_calc_rdm_movie_correlation(self):
        rdm = rsr.calc_rdm_movie(
            self.test_data_time,
            descriptor='conds',
            method='correlation',
            time_descriptor='time',
        )
        assert rdm.n_cond == 6
        assert len([r for r in rdm]) == 15
        assert rdm.rdm_descriptors['time'][0] == 0.0
        assert rdm.dissimilarity_measure == "correlation"

    def test_calc_rdm_movie_crossnobis(self):
        rdm = rsr.calc_rdm_movie(
            self.test_data_time,
            descriptor='conds',
            method='crossnobis',
            time_descriptor='time',
            cv_descriptor='fold',
        )
        assert rdm.n_cond == 6
        assert len([r for r in rdm]) == 15
        assert rdm.rdm_descriptors['time'][0] == 0.0
        assert rdm.dissimilarity_measure == "crossnobis"

    def test_calc_rdm_movie_crossnobis_no_descriptors(self):
        rdm = rsr.calc_rdm_movie(
            self.test_data_time_balanced,
            method='crossnobis',
            time_descriptor='time',
            descriptor='conds',
        )
        assert rdm.n_cond == 5

    def test_calc_rdm_movie_crossnobis_noise(self):
        noise = self.rng.standard_normal((10, 5))
        noise = np.matmul(noise.T, noise)
        rdm = rsr.calc_rdm_movie(
            self.test_data_time_balanced,
            method='crossnobis',
            time_descriptor='time',
            descriptor='conds',
            noise=noise,
        )
        assert rdm.n_cond == 5

    def test_calc_rdm_movie_rdm_movie_poisson(self):
        noise = self.rng.standard_normal((10, 5))
        noise = np.matmul(noise.T, noise)
        rdm = rsr.calc_rdm_movie(
            self.test_data_time_balanced,
            method='poisson',
            descriptor='conds',
            noise=noise,
        )
        assert rdm.n_cond == 5

    def test_calc_rdm_movie_poisson_object(self):
        """A Poisson object is passed on to the RDM of every time point; the movie
        keeps 'poisson' as its measure and the priors as descriptors"""
        from rsatoolbox.rdm.calc import calc_rdm_movie
        from rsatoolbox.rdm.measures import Poisson
        rdm = calc_rdm_movie(
            self.test_data_time_balanced,
            method=Poisson(prior_lambda=2, prior_weight=0.5),
            descriptor='conds',
        )
        self.assertEqual(rdm.dissimilarity_measure, 'poisson')
        self.assertEqual(rdm.descriptors['prior_lambda'], 2)
        self.assertEqual(rdm.descriptors['prior_weight'], 0.5)

    def test_calc_rdm_movie_binned(self):
        time = self.test_data_time.time_descriptors['time']
        bins = np.reshape(time, [5, 3])
        rdm = rsr.calc_rdm_movie(
            self.test_data_time,
            descriptor='conds',
            method='mahalanobis',
            time_descriptor='time',
            bins=bins,
        )
        assert rdm.n_cond == 6
        assert len([r for r in rdm]) == 5
        assert rdm.rdm_descriptors['time'][0] == np.mean(time[:3])


class CvDescriptorTests(unittest.TestCase):

    def test_gen_default_cv_descriptor_list_desc(self):
        """_gen_default_cv_descriptor should work with List descriptor
        """
        from rsatoolbox.rdm.calc import  _gen_default_cv_descriptor
        from rsatoolbox.data.dataset import Dataset
        ds = Dataset(
            measurements=np.zeros([4, 3]),
            obs_descriptors=dict(cond=['a', 'b', 'a', 'b'])
        )
        _gen_default_cv_descriptor(ds, 'cond')
