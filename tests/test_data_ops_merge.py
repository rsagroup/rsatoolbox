"""Tests for the merge operation on Datasets
"""
from __future__ import annotations
from unittest import TestCase
from numpy.testing import assert_array_equal


class MergeTests(TestCase):

    def test_merge_datasets_empty(self):
        """An empty input produces a dataset with no observations or channels."""
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.ops import merge_datasets
        with self.assertWarnsRegex(UserWarning, 'Received empty list'):
            merged = merge_datasets([])
        self.assertIsInstance(merged, Dataset)
        self.assertEqual(merged.measurements.shape, (0, 0))

    def test_merge_datasets_sequence_descriptors(self):
        """Keep shared sequences and repeat varying ones whole per observation."""
        import numpy

        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.ops import merge_datasets
        ds1 = Dataset(
            measurements=numpy.zeros((2, 1)),
            descriptors={
                'axes': numpy.array([1, 2]),
                'labels': ['a', 'b'],
                'position': numpy.array([0, 1])
            }
        )
        ds2 = Dataset(
            measurements=numpy.zeros((1, 1)),
            descriptors={
                'axes': numpy.array([1, 2]),
                'labels': ['c'],
                'position': numpy.array([2, 3])
            }
        )
        merged = merge_datasets([ds1, ds2])
        assert_array_equal(merged.descriptors['axes'], [1, 2])
        self.assertNotIn('labels', merged.descriptors)
        self.assertEqual(list(merged.obs_descriptors['labels']),
                         [['a', 'b'], ['a', 'b'], ['c']])
        positions = merged.obs_descriptors['position']
        self.assertEqual(positions.shape, (3,))
        assert_array_equal(numpy.stack(positions), [[0, 1], [0, 1], [2, 3]])

    def test_merge_datasets_standard(self):
        """Merge two standard datasets
        """
        from numpy.random import rand
        import numpy
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.data.ops import merge_datasets
        ds1 = Dataset(
            measurements=rand(3, 2),
            descriptors=dict(foo='bar', same='us'),
            obs_descriptors=dict(cond=numpy.array(['a', 'b', 'c'])),
            channel_descriptors=dict(name=numpy.array(['x', 'y']))
        )
        ds2 = Dataset(
            measurements=rand(3, 2)+1,
            descriptors=dict(foo='baz', same='us'),
            obs_descriptors=dict(cond=numpy.array(['b', 'c', 'd'])),
            channel_descriptors=dict(name=numpy.array(['x', 'y']))
        )
        ds = merge_datasets([ds1, ds2])
        self.assertIsInstance(ds, Dataset)
        exp_meas = numpy.concatenate([
            ds1.measurements, ds2.measurements], axis=0)
        assert_array_equal(ds.measurements, exp_meas)
        assert_array_equal(
            ds.obs_descriptors.get('cond', []),
            ['a', 'b', 'c', 'b', 'c', 'd'])
        # dataset descriptors that vary should become obs descriptor
        assert_array_equal(
            ds.obs_descriptors.get('foo', []),
            ['bar']*3 + ['baz']*3)
        # dataset descriptors that are identical should remain
        self.assertEqual(ds.descriptors.get('same'), 'us')

    def test_merge_datasets_temporal(self):
        from numpy.random import rand
        import numpy
        from rsatoolbox.data.dataset import TemporalDataset
        from rsatoolbox.data.ops import merge_datasets
        ds1 = TemporalDataset(
            measurements=rand(3, 2, 4),
            time_descriptors=dict(time=numpy.array([0, 1, 2, 3])/10),
        )
        ds2 = TemporalDataset(
            measurements=rand(3, 2, 4)+1,
            time_descriptors=dict(time=numpy.array([0, 1, 2, 3])/10)
        )
        ds = merge_datasets([ds1, ds2])
        self.assertIsInstance(ds, TemporalDataset)
        exp_meas = numpy.concatenate([
            ds1.measurements, ds2.measurements], axis=0)
        assert_array_equal(ds.measurements, exp_meas)
        assert_array_equal(
            ds.time_descriptors.get('time', []),
            [0.0, 0.1, 0.2, 0.3])
