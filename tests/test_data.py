#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_data
Test for Dataset class
@author: baihan, jdiedrichsen, adkipnis
"""

import unittest
import rsatoolbox.data as rsd
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
from scipy import stats


class TestData(unittest.TestCase):

    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        return super().setUp()

    def test_dataset_simple_init(self):
        measurements = np.zeros((10, 5))
        data = rsd.Dataset(measurements)
        self.assertEqual(data.n_obs, 10)
        self.assertEqual(data.n_channel, 5)

    def test_dataset_full_init(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array(['cond_' + str(x)
                                      for x in np.arange(10)])}
        chn_des = {'rois': np.array(['roi_' + str(x) for x in np.arange(5)])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        self.assertEqual(data.n_obs, 10)
        self.assertEqual(data.n_channel, 5)
        self.assertEqual(data.descriptors, des)
        self.assertEqual(data.obs_descriptors, obs_des)
        self.assertEqual(data.channel_descriptors, chn_des)

    def test_dataset_split_obs(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des
        )
        split_list = data.split_obs('conds')
        self.assertEqual(len(split_list), 6)
        self.assertEqual(split_list[0].n_obs, 2)
        self.assertEqual(split_list[2].n_obs, 3)
        self.assertEqual(split_list[0].n_channel, 5)
        self.assertEqual(split_list[2].n_channel, 5)
        # should promote newly equal descriptors
        self.assertEqual(split_list[0].descriptors['conds'], 0)
        self.assertEqual(split_list[2].descriptors['conds'], 2)

    def test_dataset_split_channel(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        splited_list = data.split_channel('rois')
        self.assertEqual(len(splited_list), 3)
        self.assertEqual(splited_list[0].n_obs, 10)
        self.assertEqual(splited_list[2].n_obs, 10)
        self.assertEqual(splited_list[0].n_channel, 2)
        self.assertEqual(splited_list[2].n_channel, 1)
        self.assertEqual(splited_list[1].channel_descriptors['rois'][0], 'IT')
        self.assertEqual(splited_list[0].descriptors.get('rois'), 'V1')
        self.assertEqual(splited_list[1].descriptors.get('rois'), 'IT')

    def test_dataset_subset_obs(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        subset = data.subset_obs(by='conds', value=2)
        self.assertEqual(subset.n_obs, 3)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.obs_descriptors['conds'][0], 2)
        subset = data.subset_obs(by='conds', value=[2, 3])
        self.assertEqual(subset.n_obs, 4)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.obs_descriptors['conds'][0], 2)

    def test_dataset_subset_channel(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        subset = data.subset_channel(by='rois', value='IT')
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 2)
        self.assertEqual(subset.channel_descriptors['rois'][0], 'IT')
        subset = data.subset_channel(by='rois', value=['IT', 'V4'])
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 3)
        self.assertEqual(subset.channel_descriptors['rois'][0], 'IT')
        self.assertEqual(subset.channel_descriptors['rois'][-1], 'V4')

    def test_copy(self):
        from rsatoolbox.data import Dataset
        orig = Dataset(
            measurements=self.rng.random((10, 5)),
            descriptors=dict(session=0, subj='AB'),
            obs_descriptors=dict(conds=np.array(
                [0, 0, 1, 1, 2, 2, 2, 3, 4, 5])),
            channel_descriptors=dict(
                rois=['V1', 'V1', 'IT', 'IT', 'V4'])
        )
        copy = orig.copy()
        # We don't want a reference:
        self.assertIsNot(copy, orig)
        self.assertIsNot(copy.measurements, orig.measurements)
        self.assertIsNot(
            copy.obs_descriptors.get('conds'),
            orig.obs_descriptors.get('conds')
        )
        # But check that attributes are equal
        assert_array_equal(copy.measurements, orig.measurements)
        self.assertEqual(copy.descriptors, orig.descriptors)
        assert_array_equal(
            copy.obs_descriptors.get('conds'),
            orig.obs_descriptors.get('conds')
        )
        assert_array_equal(
            copy.channel_descriptors.get('rois'),
            orig.channel_descriptors.get('rois')
        )

    def test_equality(self):
        from rsatoolbox.data import Dataset
        orig = Dataset(
            measurements=self.rng.random((10, 5)),
            descriptors=dict(session=0, subj='AB'),
            obs_descriptors=dict(conds=np.array(
                [0, 0, 1, 1, 2, 2, 2, 3, 4, 5])),
            channel_descriptors=dict(
                rois=['V1', 'V1', 'IT', 'IT', 'V4'])
        )
        other = orig.copy()
        self.assertEqual(orig, other)
        other = orig.copy()
        other.measurements[1, 1] = 1.1
        self.assertNotEqual(orig, other)
        other = orig.copy()
        other.obs_descriptors['conds'][1] = 9
        self.assertNotEqual(orig, other)
        other = orig.copy()
        other.channel_descriptors['rois'][1] = 'MT'
        self.assertNotEqual(orig, other)


class TestTemporalDataset(unittest.TestCase):

    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        return super().setUp()

    def test_temporaldataset_simple_init(self):
        measurements = np.zeros((10, 5, 15))
        data = rsd.TemporalDataset(measurements)
        self.assertEqual(data.n_obs, 10)
        self.assertEqual(data.n_channel, 5)
        self.assertEqual(data.n_time, 15)
        self.assertEqual(len(data.time_descriptors['time']), 15)
        self.assertEqual(data.time_descriptors['time'][0], 0)

    def test_temporaldataset_full_init(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array(['cond_' + str(x)
                                      for x in np.arange(10)])}
        chn_des = {'rois': np.array(['roi_' + str(x) for x in np.arange(5)])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        self.assertEqual(data.n_obs, 10)
        self.assertEqual(data.n_channel, 5)
        self.assertEqual(data.n_time, 15)
        self.assertEqual(data.descriptors, des)
        self.assertEqual(data.obs_descriptors, obs_des)
        self.assertEqual(data.channel_descriptors, chn_des)
        self.assertEqual(data.time_descriptors, tim_des)

    def test_temporaldataset_split_obs(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        splited_list = data.split_obs('conds')
        self.assertEqual(len(splited_list), 6)
        self.assertEqual(splited_list[0].n_obs, 2)
        self.assertEqual(splited_list[2].n_obs, 3)
        self.assertEqual(splited_list[0].n_channel, 5)
        self.assertEqual(splited_list[2].n_channel, 5)
        self.assertEqual(splited_list[0].n_time, 15)
        self.assertEqual(splited_list[2].n_time, 15)
        self.assertEqual(splited_list[2].obs_descriptors['conds'][0], 2)

    def test_temporaldataset_split_channel(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        splited_list = data.split_channel('rois')
        self.assertEqual(len(splited_list), 3)
        self.assertEqual(splited_list[0].n_obs, 10)
        self.assertEqual(splited_list[2].n_obs, 10)
        self.assertEqual(splited_list[0].n_channel, 2)
        self.assertEqual(splited_list[2].n_channel, 1)
        self.assertEqual(splited_list[0].n_time, 15)
        self.assertEqual(splited_list[2].n_time, 15)
        self.assertEqual(splited_list[1].channel_descriptors['rois'][0], 'IT')
        self.assertEqual(splited_list[1].descriptors['rois'], 'IT')

    def test_temporaldataset_split_time(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        splited_list = data.split_time('time')
        self.assertEqual(len(splited_list), 15)
        self.assertEqual(splited_list[0].n_obs, 10)
        self.assertEqual(splited_list[2].n_obs, 10)
        self.assertEqual(splited_list[0].n_channel, 5)
        self.assertEqual(splited_list[2].n_channel, 5)
        self.assertEqual(splited_list[0].n_time, 1)
        self.assertEqual(splited_list[2].n_time, 1)
        self.assertEqual(
            splited_list[1].time_descriptors['time'][0], tim_des['time'][1])

    def test_temporaldataset_bin_time(self):
        measurements = self.rng.random((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        bins = np.reshape(tim_des['time'], [5, 3])
        binned_data = data.bin_time('time', bins)
        self.assertEqual(binned_data.n_obs, 10)
        self.assertEqual(binned_data.n_channel, 5)
        self.assertEqual(binned_data.n_time, 5)
        self.assertEqual(
            binned_data.time_descriptors['time'][0], np.mean(bins[0]))
        self.assertEqual(binned_data.measurements[0, 0, 0], np.mean(
            measurements[0, 0, :3]))

    def test_temporaldataset_subset_obs(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        subset = data.subset_obs(by='conds', value=2)
        self.assertEqual(subset.n_obs, 3)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.n_time, 15)
        self.assertEqual(subset.obs_descriptors['conds'][0], 2)
        subset = data.subset_obs(by='conds', value=[2, 3])
        self.assertEqual(subset.n_obs, 4)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.n_time, 15)
        self.assertEqual(subset.obs_descriptors['conds'][0], 2)

    def test_temporaldataset_subset_channel(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        subset = data.subset_channel(by='rois', value='IT')
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 2)
        self.assertEqual(subset.n_time, 15)
        self.assertEqual(subset.channel_descriptors['rois'][0], 'IT')
        subset = data.subset_channel(by='rois', value=['IT', 'V4'])
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 3)
        self.assertEqual(subset.n_time, 15)
        self.assertEqual(subset.channel_descriptors['rois'][0], 'IT')
        self.assertEqual(subset.channel_descriptors['rois'][-1], 'V4')

    def test_temporaldataset_subset_time(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15)}
        data = rsd.TemporalDataset(measurements=measurements,
                                   descriptors=des,
                                   obs_descriptors=obs_des,
                                   channel_descriptors=chn_des,
                                   time_descriptors=tim_des
                                   )
        subset = data.subset_time(by='time', t_from=tim_des['time'][3],
                                  t_to=tim_des['time'][3])
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.n_time, 1)
        self.assertEqual(
            subset.time_descriptors['time'][0], tim_des['time'][3])
        subset = data.subset_time(by='time', t_from=tim_des['time'][3],
                                  t_to=tim_des['time'][5])
        self.assertEqual(subset.n_obs, 10)
        self.assertEqual(subset.n_channel, 5)
        self.assertEqual(subset.n_time, 3)
        self.assertEqual(
            subset.time_descriptors['time'][0], tim_des['time'][3])
        self.assertEqual(
            subset.time_descriptors['time'][-1], tim_des['time'][5])

    def test_temporaldataset_time_as_observations(self):
        measurements = np.zeros((10, 5, 15))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        tim_des = {'time': np.linspace(0, 1000, 15),
                   'time_formatted': ['%0.0f ms' % (x) for x in np.linspace(0, 1000, 15)]}

        data_temporal = rsd.TemporalDataset(measurements=measurements,
                                            descriptors=des,
                                            obs_descriptors=obs_des,
                                            channel_descriptors=chn_des,
                                            time_descriptors=tim_des
                                            )
        data = data_temporal.time_as_observations('time')
        self.assertEqual(data.n_obs, 150)
        self.assertEqual(data.n_channel, 5)
        self.assertEqual(len(data.obs_descriptors['time']), 150)
        self.assertEqual(data.obs_descriptors['time'][0], tim_des['time'][0])
        self.assertEqual(data.obs_descriptors['time'][10], tim_des['time'][1])
        self.assertEqual(
            data.obs_descriptors['time_formatted'][10], tim_des['time_formatted'][1])
        self.assertEqual(data.obs_descriptors['conds'][0], obs_des['conds'][0])
        self.assertEqual(data.obs_descriptors['conds'][1], obs_des['conds'][1])

    def test_temporaldataset_time_as_channels(self):
        from rsatoolbox.data.dataset import TemporalDataset
        measurements = np.zeros((3, 2, 4))  # 3 trials, 2 channels, 4 timepoints
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 1, 1])}
        chn_des = {'electrode': np.array(['A1', 'B2'])}
        tim_des = {'time': np.linspace(0, 900, 4),
                   'time_formatted': ['%0.0f ms' % (x) for x in np.linspace(0, 900, 4)]}
        data_temporal = TemporalDataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des,
            time_descriptors=tim_des
        )
        data = data_temporal.time_as_channels()
        self.assertEqual(data.n_obs, 3)
        self.assertEqual(data.n_channel, 2 * 4)
        self.assertEqual(len(data.channel_descriptors['time']), 2 * 4)
        assert_array_equal(
            data.channel_descriptors['time'],
            np.concatenate([tim_des['time'], tim_des['time']])
        )
        assert_array_equal(
            data.channel_descriptors['time_formatted'],
            tim_des['time_formatted'] + tim_des['time_formatted']
        )
        self.assertEqual(len(data.channel_descriptors['electrode']), 2 * 4)
        assert_array_equal(
            data.channel_descriptors['electrode'],
            ['A1', 'A1', 'A1', 'A1', 'B2', 'B2', 'B2', 'B2']
        )

    def test_copy(self):
        from rsatoolbox.data import TemporalDataset
        tps = np.linspace(0, 1000, 3)
        orig = TemporalDataset(
            measurements=self.rng.random((5, 4, 3)),
            descriptors=dict(session=0, subj='AB'),
            obs_descriptors=dict(conds=np.arange(5)),
            channel_descriptors=dict(
                rois=['V1', 'V2', 'V3', 'IT']),
            time_descriptors=dict(
                time=tps,
                time_formatted=['%0.0f ms' % (x) for x in tps]
            )
        )
        copy = orig.copy()
        # We don't want a reference:
        self.assertIsNot(copy, orig)
        self.assertIsNot(copy.measurements, orig.measurements)
        self.assertIsNot(
            copy.time_descriptors.get('time_formatted'),
            orig.time_descriptors.get('time_formatted')
        )
        # But check that attributes are equal
        assert_array_equal(copy.measurements, orig.measurements)
        self.assertEqual(copy.descriptors, orig.descriptors)
        assert_array_equal(
            copy.time_descriptors.get('time'),
            orig.time_descriptors.get('time')
        )
        assert_array_equal(
            copy.time_descriptors.get('time_formatted'),
            orig.time_descriptors.get('time_formatted')
        )

    def test_equality(self):
        from rsatoolbox.data import TemporalDataset
        tps = np.linspace(0, 1000, 3)
        orig = TemporalDataset(
            measurements=self.rng.random((5, 4, 3)),
            descriptors=dict(session=0, subj='AB'),
            obs_descriptors=dict(conds=np.arange(5)),
            channel_descriptors=dict(
                rois=['V1', 'V2', 'V3', 'IT']),
            time_descriptors=dict(
                time=tps,
                time_formatted=['%0.0f ms' % (x) for x in tps]
            )
        )
        other = orig.copy()
        self.assertEqual(orig, other)
        other = orig.copy()
        other.measurements[1, 1, 1] = 1.1
        self.assertNotEqual(orig, other)
        other = orig.copy()
        other.obs_descriptors['conds'][1] = 9
        self.assertNotEqual(orig, other)
        other = orig.copy()
        other.time_descriptors['time'][1] = 99
        self.assertNotEqual(orig, other)
        other = orig.copy()
        other.time_descriptors['time_formatted'][1] = 'Wednesday'
        self.assertNotEqual(orig, other)


class TestDataComputations(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        measurements = self.rng.random((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        self.test_data = rsd.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des
        )

    def test_average(self):
        avg = rsd.average_dataset(self.test_data)
        self.assertEqual(avg.shape, (5,))

    def test_average_by(self):
        avg, descriptor, n_obs = rsd.average_dataset_by(
            self.test_data, 'conds')
        self.assertEqual(avg.shape, (6, 5))
        self.assertEqual(len(descriptor), 6)
        self.assertEqual(descriptor[-1], 5)
        assert (np.all(self.test_data.measurements[-1] == avg[-1]))


class TestNoiseComputations(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.residuals = self.rng.random((100, 25))
        self.residuals = self.residuals - np.mean(self.residuals, axis=0,
                                                  keepdims=True)
        res_list = []
        for i in range(3):
            residuals = self.rng.random((100, 25))
            residuals = residuals - np.mean(residuals, axis=0, keepdims=True)
            res_list.append(residuals)
        self.res_list = res_list
        self.dataset = rsd.Dataset(
            self.residuals,
            obs_descriptors={'obs': np.repeat(np.arange(10), 10)})

    def test_cov(self):
        from rsatoolbox.data import cov_from_residuals
        cov = cov_from_residuals(self.residuals)
        np.testing.assert_equal(cov.shape, [25, 25])

    def test_cov_list(self):
        from rsatoolbox.data import cov_from_residuals
        cov = cov_from_residuals(self.res_list)
        assert len(cov) == 3
        np.testing.assert_equal(cov[0].shape, [25, 25])

    def test_cov_list_dofs(self):
        """With a list of residuals and a list of dofs, each residual matrix gets
        its own covariance, estimated with its own dof
        """
        from rsatoolbox.data import cov_from_residuals
        dofs = [99, 98, 97]
        covs = cov_from_residuals(self.res_list, dof=dofs)
        self.assertEqual(len(covs), 3)
        for residuals, dof, cov in zip(self.res_list, dofs, covs):
            assert_allclose(cov, cov_from_residuals(residuals, dof=dof))

    def test_prec(self):
        from rsatoolbox.data import prec_from_residuals
        cov = prec_from_residuals(self.residuals)
        np.testing.assert_equal(cov.shape, [25, 25])

    def test_prec_list(self):
        from rsatoolbox.data import prec_from_residuals
        cov = prec_from_residuals(self.res_list)
        assert len(cov) == 3
        np.testing.assert_equal(cov[0].shape, [25, 25])

    def test_unbalanced(self):
        from rsatoolbox.data import cov_from_unbalanced
        cov = cov_from_unbalanced(self.dataset, 'obs')
        np.testing.assert_equal(cov.shape, [25, 25])

    def test_dataset(self):
        from rsatoolbox.data import cov_from_measurements
        cov = cov_from_measurements(self.dataset, 'obs')
        np.testing.assert_equal(cov.shape, [25, 25])

    def test_equal(self):
        from rsatoolbox.data import cov_from_measurements, cov_from_unbalanced
        cov1 = cov_from_measurements(self.dataset, 'obs')
        cov2 = cov_from_unbalanced(self.dataset, 'obs')
        np.testing.assert_allclose(cov1, cov2)

    def test_equal_non_square(self):
        """cov_from_measurements matches cov_from_unbalanced also when the number
        of conditions differs from the number of repetitions per condition"""
        from rsatoolbox.data import Dataset, cov_from_measurements, cov_from_unbalanced
        dataset = Dataset(
            self.residuals[:12],
            obs_descriptors={'obs': np.repeat(np.arange(4), 3)}
        )
        for method in ['full', 'diag', 'shrinkage_eye', 'shrinkage_diag']:
            cov1 = cov_from_measurements(dataset, 'obs', method=method)
            cov2 = cov_from_unbalanced(dataset, 'obs', method=method)
            assert_allclose(cov1, cov2, err_msg=method)

    def test_check_demean_dof(self):
        """A dataset split by condition gives an n_cond x n_channel x n_rep
        tensor. Removing one mean per condition leaves n_cond * (n_rep - 1)
        degrees of freedom."""
        from rsatoolbox.data import Dataset
        from rsatoolbox.data.noise import _check_demean
        dataset = Dataset(
            self.rng.random((12, 25)),
            obs_descriptors={'obs': np.repeat(np.arange(4), 3)}
        )
        tensor, _ = dataset.get_measurements_tensor('obs')
        assert_equal(tensor.shape, [4, 25, 3])
        matrix, dof = _check_demean(tensor)
        self.assertEqual(dof, 4 * (3 - 1))
        assert_equal(matrix.shape, [12, 25])

    def test_cov_from_unbalanced_shrinkage_diag_uses_residual_dof(self):
        """shrinkage_diag estimates its shrinkage from the residual dof, not from n - 1.

        Two channels are measured in 4 conditions, twice each. In three conditions the
        channels move together; in the fourth they move in opposite directions. The two
        repetitions of each condition mirror each other, so every condition mean is zero
        and the measurements are their own residuals.

        Removing the means of the 4 conditions from 8 observations leaves 4 degrees of
        freedom. Counting with those, each channel has variance 2, the covariance is 1,
        and the correlation is 1/2. With so few observations that correlation is
        uncertain, so the covariance is shrunk halfway towards zero, to 1/2. The
        variances are not shrunk. See e.g. Schäfer & Strimmer (2005).

        Counting with n - 1 = 7 instead understates the correlation, and the covariance
        is shrunk all the way to zero.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import cov_from_unbalanced
        agree = [[1, 1], [-1, -1]]
        disagree = [[1, -1], [-1, 1]]
        dataset = Dataset(
            np.array(agree * 3 + disagree, dtype=float),
            obs_descriptors={'conds': np.repeat(np.arange(4), 2)}
        )
        cov = cov_from_unbalanced(dataset, 'conds', method='shrinkage_diag')
        # Var(r) = 1/8 and r^2 = 1/4, so lambda = Var(r) / r^2 = 1/2
        assert_allclose(cov, [[2, 1 / 2], [1 / 2, 2]])

    def test_cov_from_unbalanced_single_obs_shrinkage_analytical(self):
        """Single-observation conditions are warned and excluded so their zero
        residual rows do not bias shrinkage_diag estimation."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import cov_from_unbalanced
        agree = [[1, 1], [-1, -1]]
        disagree = [[1, -1], [-1, 1]]
        extra = [[10, -5], [-3, 7], [4, 2], [-8, -1]]
        dataset = Dataset(
            np.array(agree * 3 + disagree + extra, dtype=float),
            obs_descriptors={'conds': np.concatenate([
                np.repeat(np.arange(4), 2), np.arange(4, 8)
            ])}
        )
        with self.assertWarns(UserWarning):
            cov = cov_from_unbalanced(dataset, 'conds', method='shrinkage_diag')
        assert_allclose(cov, [[2, 1 / 2], [1 / 2, 2]])

    def test_cov_from_unbalanced_single_obs_matches_without_singletons(self):
        """Appending single-observation conditions warns and yields the exact
        same covariance and precision matrices as the dataset without them."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import cov_from_unbalanced, prec_from_unbalanced
        counts = [3, 4, 2, 5, 3]
        measurements = self.rng.normal(size=(sum(counts), 8))
        conds = np.repeat(np.arange(len(counts)), counts)
        extra = self.rng.normal(scale=10.0, size=(3, 8))
        extra_conds = np.array([5, 6, 7])
        ds_clean = Dataset(measurements, obs_descriptors={'conds': conds})
        ds_single = Dataset(
            np.vstack([measurements, extra]),
            obs_descriptors={'conds': np.concatenate([conds, extra_conds])}
        )
        for method in ['full', 'diag', 'shrinkage_eye', 'shrinkage_diag']:
            cov_clean = cov_from_unbalanced(ds_clean, 'conds', method=method)
            with self.assertWarns(UserWarning):
                cov_single = cov_from_unbalanced(ds_single, 'conds', method=method)
            assert_allclose(cov_single, cov_clean)
        prec_clean = prec_from_unbalanced(ds_clean, 'conds', method='shrinkage_diag')
        with self.assertWarns(UserWarning):
            prec_single = prec_from_unbalanced(
                ds_single, 'conds', method='shrinkage_diag'
            )
        assert_allclose(prec_single, prec_clean)

    def test_cov_from_unbalanced_all_single_obs_raises(self):
        """Raise ValueError when every condition has only a single observation."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.noise import cov_from_unbalanced
        dataset = Dataset(
            self.rng.normal(size=(5, 3)),
            obs_descriptors={'conds': np.arange(5)}
        )
        with self.assertRaises(ValueError):
            cov_from_unbalanced(dataset, 'conds')

    def test_cov_from_unbalanced_no_warning_without_singletons(self):
        """Emit no warning when every condition has at least two observations."""
        import warnings

        from rsatoolbox.data.noise import cov_from_unbalanced
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cov_from_unbalanced(self.dataset, 'obs')
        self.assertEqual(len(caught), 0)


class TestSigmaK(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.n_voxels = 10
        self.n_cond = 3
        self.n_fold = 1000
        self.n_patterns = self.n_cond * self.n_fold
        self.sigma_k_true = np.array([[1.0, 0.5, 0.2],
                                      [0.5, 2.0, 0.3],
                                      [0.2, 0.3, 3.0]])
        self.measurements_full = stats.matrix_normal(
            mean=np.zeros((self.n_cond, self.n_voxels)),
            rowcov=self.sigma_k_true, colcov=np.eye(self.n_voxels), seed=42).rvs(self.n_fold).reshape(
            self.n_fold * self.n_cond, self.n_voxels)
        self.obs_full = np.tile(np.arange(self.n_cond), self.n_fold)
        self.fold_full = np.repeat(np.arange(self.n_fold), self.n_cond)
        self.dataset_full = rsd.Dataset(
            self.measurements_full,
            obs_descriptors={'obs': self.obs_full,
                             'fold': self.fold_full})
        # Discard 1000 trials to make sure nothing breaks
        trials_to_remove = np.sort(self.rng.choice(np.arange(self.n_cond, self.n_patterns),
                                                   size=1000,
                                                   replace=False))
        self.dataset_subset = rsd.Dataset(
            np.delete(self.measurements_full, trials_to_remove, axis=0),
            obs_descriptors={
                'obs': np.delete(self.obs_full, trials_to_remove, axis=0),
                'fold': np.delete(self.fold_full, trials_to_remove, axis=0)}
        )

    def test_shape(self):
        from rsatoolbox.data import sigmak_from_measurements
        sigmak = sigmak_from_measurements(self.dataset_full, 'obs', 'fold')
        np.testing.assert_equal(sigmak.shape, [self.n_cond, self.n_cond])

    def test_values_full(self):
        from rsatoolbox.data import sigmak_from_measurements
        sigmak = sigmak_from_measurements(self.dataset_full, 'obs', 'fold')
        np.testing.assert_allclose(sigmak, self.sigma_k_true, rtol=0.2)

    def test_values_unbalanced(self):
        from rsatoolbox.data import sigmak_from_measurements
        sigmak = sigmak_from_measurements(self.dataset_subset, 'obs', 'fold')
        np.testing.assert_allclose(sigmak, self.sigma_k_true, rtol=0.2)


class TestSave(unittest.TestCase):

    def test_dict_conversion(self):
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        data_dict = data.to_dict()
        data_loaded = rsd.dataset_from_dict(data_dict)
        assert type(data_loaded) is type(data)
        assert data_loaded.n_channel == data.n_channel
        assert np.all(data_loaded.obs_descriptors['conds'] == obs_des['conds'])
        assert np.all(data_loaded.channel_descriptors['rois']
                      == chn_des['rois'])
        assert data_loaded.descriptors['subj'] == 0

    def test_save_load(self):
        import io
        f = io.BytesIO()  # Essentially a Mock file
        measurements = np.zeros((10, 5))
        des = {'session': 0, 'subj': 0}
        obs_des = {'conds': np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5])}
        chn_des = {'rois': np.array(['V1', 'V1', 'IT', 'IT', 'V4'])}
        data = rsd.Dataset(measurements=measurements,
                           descriptors=des,
                           obs_descriptors=obs_des,
                           channel_descriptors=chn_des
                           )
        data.save(f, file_type='hdf5')
        data_loaded = rsd.load_dataset(f, file_type='hdf5')
        assert data_loaded.n_channel == data.n_channel
        assert np.all(data_loaded.obs_descriptors['conds'] == obs_des['conds'])
        assert np.all(data_loaded.channel_descriptors['rois']
                      == chn_des['rois'])
        assert data_loaded.descriptors['subj'] == 0


class TestOESplit(unittest.TestCase):

    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        return super().setUp()

    def test_oe_split(self):
        measurements = self.rng.random((4, 10))
        des = {'session': 0, 'subj': 0}
        chn_des = {'rois': np.array([chr(i) for i in range(65, 75)])}

        self.full_data = rsd.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors={
                'conds': np.array([str(i) for i in range(1, 5)])},
            channel_descriptors=chn_des
        )
        self.odd_data = rsd.Dataset(
            measurements=measurements[0::2],
            descriptors=des,
            obs_descriptors={
                'conds': np.array([str(i) for i in range(1, 5, 2)])},
            channel_descriptors=chn_des
        )
        self.even_data = rsd.Dataset(
            measurements=measurements[1::2],
            descriptors=des,
            obs_descriptors={
                'conds': np.array([str(i) for i in range(2, 5, 2)])},
            channel_descriptors=chn_des
        )
        self.odd_split, self.even_split = \
            self.full_data.odd_even_split('conds')
        np.testing.assert_array_equal(
            self.odd_data.measurements,
            self.odd_split.measurements)
        self.assertEqual(self.odd_data.descriptors,
                         self.odd_split.descriptors)
        np.testing.assert_array_equal(
            self.odd_data.obs_descriptors['conds'],
            self.odd_split.obs_descriptors['conds'])
        np.testing.assert_array_equal(
            self.odd_data.channel_descriptors['rois'],
            self.odd_split.channel_descriptors['rois'])
        np.testing.assert_array_equal(
            self.even_data.measurements,
            self.even_split.measurements)
        self.assertEqual(self.even_data.descriptors,
                         self.even_split.descriptors)
        np.testing.assert_array_equal(
            self.even_data.obs_descriptors['conds'],
            self.even_split.obs_descriptors['conds'])
        np.testing.assert_array_equal(
            self.even_data.channel_descriptors['rois'],
            self.even_split.channel_descriptors['rois'])

    def test_odd_even_split_empty_half(self):
        """When all observations fall into one half, the other half is an empty
        Dataset with the same channels and descriptors"""
        from rsatoolbox.data.dataset import Dataset
        dataset = Dataset(
            measurements=np.ones((2, 3)),
            descriptors={'subj': 0},
            obs_descriptors={'conds': np.array(['1', '1'])},
            channel_descriptors={'rois': np.array(['A', 'B', 'C'])},
        )
        odd_split, even_split = dataset.odd_even_split('conds')
        self.assertEqual(odd_split.n_obs, 2)
        self.assertIsInstance(even_split, Dataset)
        self.assertEqual(even_split.measurements.shape, (0, 3))
        self.assertEqual(even_split.descriptors, {'subj': 0})
        assert_array_equal(even_split.channel_descriptors['rois'], ['A', 'B', 'C'])

    def test_odd_even_split_nested(self):
        measurements = self.rng.random((16, 10))
        des = {'session': 0, 'subj': 0}
        chn_des = {'rois': np.array([chr(i) for i in range(65, 75)])}
        conds = np.array([str(i) for i in range(1, 5)])
        runs = np.array([i for i in range(1, 5)])
        self.full_data = rsd.Dataset(
            measurements=measurements,
            descriptors=des,
            obs_descriptors={'conds': np.hstack((conds, conds, conds, conds)),
                             'runs': np.repeat(runs, 4)},
            channel_descriptors=chn_des
        )
        self.odd_data = rsd.Dataset(
            measurements=np.append(measurements[0:4], measurements[8:12],
                                   axis=0),
            descriptors=des,
            obs_descriptors={'conds': np.hstack((conds, conds)),
                             'runs': np.repeat(runs[0::2], 4)},
            channel_descriptors=chn_des
        )
        self.even_data = rsd.Dataset(
            measurements=np.append(measurements[4:8], measurements[12:16],
                                   axis=0),
            descriptors=des,
            obs_descriptors={'conds': np.hstack((conds, conds)),
                             'runs': np.repeat(runs[1::2], 4)},
            channel_descriptors=chn_des
        )
        self.odd_split, self.even_split = self.full_data.nested_odd_even_split(
            'conds', 'runs')
        self.odd_split.sort_by('runs')
        self.even_split.sort_by('runs')
        np.testing.assert_array_equal(
            self.odd_data.measurements,
            self.odd_split.measurements)
        self.assertEqual(self.odd_data.descriptors,
                         self.odd_split.descriptors)
        np.testing.assert_array_equal(
            self.odd_data.obs_descriptors['conds'],
            self.odd_split.obs_descriptors['conds'])
        np.testing.assert_array_equal(
            self.odd_data.channel_descriptors['rois'],
            self.odd_split.channel_descriptors['rois'])
        np.testing.assert_array_equal(
            self.even_data.measurements,
            self.even_split.measurements)
        self.assertEqual(self.even_data.descriptors,
                         self.even_split.descriptors)
        np.testing.assert_array_equal(
            self.even_data.obs_descriptors['conds'],
            self.even_split.obs_descriptors['conds'])
        np.testing.assert_array_equal(
            self.even_data.channel_descriptors['rois'],
            self.even_split.channel_descriptors['rois'])


if __name__ == '__main__':
    unittest.main()
