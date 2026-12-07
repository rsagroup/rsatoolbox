#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Definition of RSA Dataset class and TemporalDataset

@author: baihan, jdiedrichsen, bpeters, adkipnis
"""

from __future__ import annotations
from typing import List, Optional
from warnings import warn
from copy import deepcopy
import numpy as np
from numpy import ndarray
from pandas import DataFrame
from scipy.linalg import sqrtm
from rsatoolbox.data.ops import merge_datasets
from rsatoolbox.data.noise import sigmak_from_measurements
from rsatoolbox.util.data_utils import get_unique_unsorted
from rsatoolbox.util.data_utils import get_unique_inverse
from rsatoolbox.util.descriptor_utils import check_descriptor_length_error
from rsatoolbox.util.descriptor_utils import subset_descriptor
from rsatoolbox.util.descriptor_utils import num_index
from rsatoolbox.util.descriptor_utils import format_descriptor
from rsatoolbox.util.descriptor_utils import parse_input_descriptor
from rsatoolbox.util.descriptor_utils import desc_eq
from rsatoolbox.io.hdf5 import read_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl
from rsatoolbox.data.base import DatasetBase


class Dataset(DatasetBase):
    """
    Dataset class is a standard version of DatasetBase.
    It contains one data set - or multiple data sets with the same structure
    """

    def __eq__(self, other: object) -> bool:
        """Test for equality
        This magic method gets called when you compare two
        Datasets objects: `ds1 == ds2`.
        True if the objects are of the same type, and
        measurements and descriptors are equal.

        Args:
            other (Dataset): The second Dataset to compare to

        Returns:
            bool: True if the objects' properties are equal
        """
        if isinstance(other, Dataset):
            return all([
                np.all(self.measurements == other.measurements),
                self.descriptors == other.descriptors,
                desc_eq(self.obs_descriptors, other.obs_descriptors),
                desc_eq(self.channel_descriptors, other.channel_descriptors),
            ])
        return False

    @staticmethod
    def _from_parts(measurements, descriptors, obs_descriptors, channel_descriptors,
                    check_dims=True, channel_indices=None):
        """Construct a derived dataset from stored rows and selected channels."""
        return Dataset(measurements, descriptors, obs_descriptors, channel_descriptors,
                       check_dims=check_dims)

    def copy(self) -> Dataset:
        """Return a copy of this object, with all properties
        equal to the original's

        Returns:
            Dataset: Value copy
        """
        return self._from_parts(
            measurements=self.measurements.copy(),
            descriptors=deepcopy(self.descriptors),
            obs_descriptors=deepcopy(self.obs_descriptors),
            channel_descriptors=deepcopy(self.channel_descriptors)
        )

    def split_obs(self, by):
        """ Returns a list Datasets splited by obs

        Args:
            by(String): the descriptor by which the splitting is made

        Returns:
            list of Datasets, split by the selected obs_descriptor
        """
        unique_values, inverse = get_unique_inverse(self.obs_descriptors[by])
        dataset_list = []
        for i_v, _ in enumerate(unique_values):
            selection = np.where(inverse == i_v)[0]
            measurements = self.measurements[selection, :]
            descriptors = self.descriptors.copy()
            descriptors[by] = unique_values[i_v]
            obs_descriptors = subset_descriptor(
                self.obs_descriptors, selection)
            channel_descriptors = self.channel_descriptors
            dataset = self._from_parts(
                measurements, descriptors, obs_descriptors, channel_descriptors,
                check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def split_channel(self, by):
        """ Returns a list Datasets splited by channels

        Args:
            by(String): the descriptor by which the split is done

        Returns:
            list of Datasets,  split by the selected channel_descriptor
        """
        unique_values, inverse = get_unique_inverse(self.channel_descriptors[by])
        dataset_list = []
        for i_v, v in enumerate(unique_values):
            selection = np.where(inverse == i_v)[0]
            measurements = self.measurements[:, selection]
            descriptors = self.descriptors.copy()
            descriptors[by] = v
            obs_descriptors = self.obs_descriptors
            channel_descriptors = subset_descriptor(
                self.channel_descriptors, selection)
            dataset = self._from_parts(
                measurements, descriptors, obs_descriptors, channel_descriptors,
                check_dims=False, channel_indices=selection)
            dataset_list.append(dataset)
        return dataset_list

    def subset_obs(self, by, value):
        """ Returns a subsetted Dataset defined by certain obs value

        Args:
            by(String): the descriptor by which the subset selection
                is made from obs dimension
            value:      the value by which the subset selection is made
                from obs dimension

        Returns:
            Dataset, with subset defined by the selected obs_descriptor

        """
        selection = num_index(self.obs_descriptors[by], value)
        measurements = self.measurements[selection, :]
        descriptors = self.descriptors
        obs_descriptors = subset_descriptor(
            self.obs_descriptors, selection)
        channel_descriptors = self.channel_descriptors
        dataset = self._from_parts(
            measurements, descriptors, obs_descriptors, channel_descriptors)
        return dataset

    def subset_channel(self, by, value):
        """ Returns a subsetted Dataset defined by certain channel value

        Args:
            by(String): the descriptor by which the subset selection is
                made from channel dimension
            value:      the value by which the subset selection is made
                from channel dimension

        Returns:
            Dataset, with subset defined by the selected channel_descriptor

        """
        selection = num_index(self.channel_descriptors[by], value)
        measurements = self.measurements[:, selection]
        descriptors = self.descriptors
        obs_descriptors = self.obs_descriptors
        channel_descriptors = subset_descriptor(
            self.channel_descriptors, selection)
        dataset = self._from_parts(
            measurements, descriptors, obs_descriptors, channel_descriptors,
            channel_indices=selection)
        return dataset

    def sort_by(self, by):
        """ sorts the dataset by a given observation descriptor

        Args:
            by(String): the descriptor by which the dataset shall be sorted

        Returns:
            ---

        """
        desc = self.obs_descriptors[by]
        order = np.argsort(desc, kind='stable')
        self.measurements = self.measurements[order]
        self.obs_descriptors = subset_descriptor(self.obs_descriptors, order)

    def get_measurements(self):
        "Getter function for measurements"
        return self.measurements.copy()

    def get_measurements_tensor(self, by):
        """ Returns a tensor version of the measurements array, split by an
        observation descriptor. This procedure will keep the order of
        measurements the same as it is in the dataset.

        Args:
            by(String):
                the descriptor by which the splitting is made

        Returns:
            measurements_tensor (numpy.ndarray):
                n_obs_rest x n_channel x n_obs_by 3d-array, where n_obs_by is
                are the unique values that the obs_descriptor "by" takes, and
                n_obs_rest is the remaining number of observations per unique
                instance of "by"

        """
        assert by in self.obs_descriptors.keys(), \
            "third dimension not in obs_descriptors"
        unique_values = get_unique_unsorted(self.obs_descriptors[by])
        measurements_list = []
        for v in unique_values:
            selection = np.array([desc == v
                                  for desc in self.obs_descriptors[by]])
            measurements_subset = self.measurements[selection, :]
            measurements_list.append(measurements_subset)
        measurements_tensor = np.stack(measurements_list, axis=0)
        measurements_tensor = np.swapaxes(measurements_tensor, 1, 2)
        return measurements_tensor, unique_values

    def _merge_obs_parts(self, parts):
        if parts:
            return merge_datasets(parts)
        return self._from_parts(self.measurements[:0], self.descriptors,
                                subset_descriptor(self.obs_descriptors, []), self.channel_descriptors)

    def odd_even_split(self, obs_desc):
        """
        Perform a simple odd-even split on an rsatoolbox dataset. It will be
        partitioned into n different datasets, where n is the number of
        distinct values on dataset.obs_descriptors[obs_desc].
        The resulting list will be split into odd and even (index) subset.
        The datasets contained in these subsets will then be merged.

        Args:
            obs_desc (str):
                Observation descriptor, basis for partitioning (must contained
                in keys of dataset.obs_descriptors)

        Returns:
            odd_split (Dataset):
                subset of the Dataset with odd list-indices after partitioning
                according to obs_desc
            even_split (Dataset):
                subset of the Dataset with even list-indices after partitioning
                according to obs_desc
        """
        assert obs_desc in self.obs_descriptors.keys(), \
            "obs_desc must be contained in keys of dataset.obs_descriptors"
        ds_part = self.split_obs(obs_desc)
        odd_list = ds_part[0::2]
        even_list = ds_part[1::2]
        odd_split = self._merge_obs_parts(odd_list)
        even_split = self._merge_obs_parts(even_list)
        return odd_split, even_split

    def nested_odd_even_split(self, l1_obs_desc, l2_obs_desc):
        """
        Nested version of odd_even_split, where dataset is first partitioned
        according to the l1_obs_desc and each partition is again partitioned
        according to the l2_obs_desc (after which the actual oe-split occurs).

        Useful for balancing, especially if the order of your measurements is
        inconsistent, or if the two descriptors are not orthogonalized. It's
        advised to apply .sort_by(l2_obs_desc) to the output of this function.

        Args:
            l1_obs_desc (str):
                Observation descriptor, basis for level 1 partitioning
                (must contained in keys of dataset.obs_descriptors)

        Returns:
            odd_split (Dataset):
                subset of the Dataset with odd list-indices after partitioning
                according to obs_desc
            even_split (Dataset):
                subset of the Dataset with even list-indices after partitioning
                according to obs_desc

        """
        assert l1_obs_desc and l2_obs_desc in self.obs_descriptors.keys(), \
            "observation descriptors must be contained in keys " \
            + "of dataset.obs_descriptors"
        ds_part = self.split_obs(l1_obs_desc)
        odd_list = []
        even_list = []
        for partition in ds_part:
            odd_split, even_split = partition.odd_even_split(l2_obs_desc)
            odd_list.append(odd_split)
            even_list.append(even_split)
        odd_split = self._merge_obs_parts(odd_list)
        even_split = self._merge_obs_parts(even_list)
        return odd_split, even_split

    @staticmethod
    def from_df(df: DataFrame,
                channels: Optional[List] = None,
                channel_descriptor: Optional[str] = None) -> Dataset:
        """Create a Dataset from a Pandas DataFrame

        Float columns are interpreted as channels, and their names stored as a
        channel descriptor "name".
        Columns of any other datatype will be interpreted as observation
        descriptors, unless they have the same value throughout,
        in which case they will be interpreted as Dataset descriptor.

        Args:
            df (DataFrame): a long-format DataFrame
            channels (list): list of column names to interpret as channels.
                By default all float columns are considered channels.
            channel_descriptor (str): Name of the channel descriptor to create
                on the Dataset which contains the column names.
                Default is "name".

        Returns:
            Dataset: Dataset representing the data from the DataFrame
        """
        if channels is None:
            channels = [c for (c, t) in df.dtypes.items() if 'float' in str(t)]
        if channel_descriptor is None:
            channel_descriptor = 'name'
        descriptors = set(df.columns).difference(channels)
        ds_descriptors, obs_descriptors = dict(), dict()
        for desc in descriptors:
            if df[desc].unique().size == 1:
                ds_descriptors[desc] = df[desc][0]
            else:
                obs_descriptors[desc] = list(df[desc])
        return Dataset(
            measurements=df[channels].values,
            descriptors=ds_descriptors,
            obs_descriptors=obs_descriptors,
            channel_descriptors={channel_descriptor: channels}
        )

    def to_df(self, channel_descriptor: Optional[str] = None) -> DataFrame:
        """returns a Pandas DataFrame representing this Dataset

        Channels, observation descriptors and Dataset descriptors make up the
        columns. Rows represent observations.

        Note that channel descriptors beyond the one used for the column names
        will not be represented.

        Args:
            channel_descriptor: Which channel descriptor to use to
                label the data columns in the Dataframe. Defaults to the
                first channel descriptor.

        Returns:
            DataFrame: A pandas DataFrame representing the Dataset
        """
        desc = channel_descriptor or list(self.channel_descriptors.keys())[0]
        ch_names = self.channel_descriptors[desc]
        df = DataFrame(self.measurements, columns=ch_names)
        all_descriptors = {**self.obs_descriptors, **self.descriptors}
        for dname, dval in all_descriptors.items():
            df[dname] = dval
        return df

    def frame(self, descriptor: str, include_all_zeros: bool = True,
              all_c_scale: Optional[float] = 1.0, noise: Optional[ndarray] = None,
              labels: Optional[tuple] = None) -> Dataset:
        """Returns a copy with the frame patterns of framed RSA added

        Framed RSA adds two patterns to the conditions: the all-zero pattern,
        and the all-c pattern, with every channel equal to a value c. The
        distances to these patterns make the RDM sensitive to the mean
        response to each condition (Taylor, Schütt & Kriegeskorte, bioRxiv,
        doi:10.1101/2025.07.10.664257).

        One all-zero and one all-c observation are appended for each
        combination of the other obs descriptors that occurs in the data (e.g.
        one per crossvalidation fold). The obs descriptor 'framing' marks each
        observation as 'original', 'all_z' or 'all_c', and
        descriptors['frame_descriptor'] records the condition descriptor.

        The frame patterns get their own condition labels. For integer labels,
        these are the two largest int64 values (all-zero, then all-c), so that
        they sort last and are the same in every dataset; the condition
        descriptor is converted to int64. For string labels, they are 'all_z'
        and 'all_c'.

        Args:
            descriptor (str): the obs descriptor that defines the conditions,
                e.g. the stimulus; integer or string labels
            include_all_zeros (bool): whether to add the all-zero pattern
                (default: True)
            all_c_scale (float or None): the size of the all-c pattern: the
                ratio of its norm to the mean norm of the observations; None
                leaves it out (default: 1.0)
            noise (ndarray): n_channel x n_channel noise precision matrix, as
                for calc_rdm; the norms for all_c_scale are then measured after
                whitening (default: identity)
            labels (tuple): own condition labels for the all-zero and all-c
                patterns, of the same type as the other labels and not used by
                them. Use the same labels for datasets whose RDMs you combine.

        Returns:
            Dataset: the framed dataset

        Raises:
            ValueError: if the dataset already has a 'framing' obs descriptor,
                if the condition labels aren't one integer or string per
                observation, or if the frame labels clash with them
        """
        if 'framing' in self.obs_descriptors:
            raise ValueError("This dataset already has an obs descriptor 'framing'")
        values, frame_labels = _frame_labels(
            np.asarray(self.obs_descriptors[descriptor]), labels)
        if noise is None:
            noise = np.eye(self.n_channel)
        combos = _framing_combinations(self.obs_descriptors, descriptor)
        others = [key for key in self.obs_descriptors if key != descriptor]
        kinds = ['all_z'] * include_all_zeros + ['all_c'] * (all_c_scale is not None)
        frame_rows = {'all_z': np.zeros((len(combos), self.n_channel))}
        if all_c_scale is not None:
            c = _all_c_value(self.measurements, noise, all_c_scale)
            frame_rows['all_c'] = np.full((len(combos), self.n_channel), c)
        obs_descriptors = {}
        for key, original in self.obs_descriptors.items():
            original = values if key == descriptor else np.asarray(original)
            parts = [original]
            for kind in kinds:
                if key == descriptor:
                    parts.append(np.full(len(combos), frame_labels[kind]))
                else:
                    i_key = others.index(key)
                    parts.append(np.array([combo[i_key] for combo in combos],
                                          dtype=original.dtype))
            obs_descriptors[key] = np.concatenate(parts)
        obs_descriptors['framing'] = np.array(
            ['original'] * self.n_obs + [kind for kind in kinds for _ in combos])
        descriptors = deepcopy(self.descriptors)
        descriptors['frame_descriptor'] = descriptor
        return Dataset(
            measurements=np.vstack([self.measurements] + [frame_rows[k] for k in kinds]),
            descriptors=descriptors,
            obs_descriptors=obs_descriptors,
            channel_descriptors=deepcopy(self.channel_descriptors))


class TemporalDataset(Dataset):
    """
    TemporalDataset for spatio-temporal datasets

    Args:
        measurements (numpy.ndarray): n_obs x n_channel x time 3d-array,
        descriptors (dict):           descriptors (metadata)
        obs_descriptors (dict):       observation descriptors (all
            are array-like with shape = (n_obs,...))
        channel_descriptors (dict):   channel descriptors (all are
            array-like with shape = (n_channel,...))
        time_descriptors (dict):      time descriptors (alls are
            array-like with shape= (n_time,...))

            time_descriptors needs to contain one key 'time' that
            specifies the time-coordinate. if None is provided, 'time' is
            set as (0, 1, ..., n_time-1)

    Returns:
        dataset object
    """

    def __init__(self, measurements, descriptors=None,
                 obs_descriptors=None, channel_descriptors=None,
                 time_descriptors=None, check_dims=True):

        if measurements.ndim != 3:
            raise AttributeError(
                "measurements must be in dimension n_obs x n_channel x time")

        self.measurements = measurements
        self.n_obs, self.n_channel, self.n_time = self.measurements.shape

        if time_descriptors is None:
            time_descriptors = {'time': np.arange(self.n_time)}
        elif 'time' not in time_descriptors:
            time_descriptors['time'] = np.arange(self.n_time)
            raise Warning(
                "there was no 'time' provided in dictionary time_descriptors"
                "\n'time' will be set to (0, 1, ..., n_time-1)")

        if check_dims:
            check_descriptor_length_error(obs_descriptors,
                                          "obs_descriptors",
                                          self.n_obs
                                          )
            check_descriptor_length_error(channel_descriptors,
                                          "channel_descriptors",
                                          self.n_channel
                                          )
            check_descriptor_length_error(time_descriptors,
                                          "time_descriptors",
                                          self.n_time
                                          )
        self.descriptors = parse_input_descriptor(descriptors)
        self.obs_descriptors = parse_input_descriptor(obs_descriptors)
        self.channel_descriptors = parse_input_descriptor(channel_descriptors)
        self.time_descriptors = parse_input_descriptor(time_descriptors)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TemporalDataset):
            return all([
                np.all(self.measurements == other.measurements),
                self.descriptors == other.descriptors,
                desc_eq(self.obs_descriptors, other.obs_descriptors),
                desc_eq(self.channel_descriptors, other.channel_descriptors),
                desc_eq(self.time_descriptors, other.time_descriptors)
            ])
        return False

    def __str__(self):
        """
        defines the output of print
        """
        string_desc = format_descriptor(self.descriptors)
        string_obs_desc = format_descriptor(self.obs_descriptors)
        string_channel_desc = format_descriptor(self.channel_descriptors)
        string_time_desc = format_descriptor(self.time_descriptors)
        if self.measurements.shape[0] > 5:
            measurements = self.measurements[:5, :, :]
        else:
            measurements = self.measurements
        return (f'rsatoolbox.data.{self.__class__.__name__}\n'
                f'measurements = \n{measurements}\n...\n\n'
                f'descriptors: \n{string_desc}\n\n'
                f'obs_descriptors: \n{string_obs_desc}\n\n'
                f'channel_descriptors: \n{string_channel_desc}\n'
                f'time_descriptors: \n{string_time_desc}\n'
                )

    def copy(self) -> TemporalDataset:
        """Return a copy of this object, with all properties
        equal to the original's

        Returns:
            Dataset: Value copy
        """
        return TemporalDataset(
            measurements=self.measurements.copy(),
            descriptors=deepcopy(self.descriptors),
            obs_descriptors=deepcopy(self.obs_descriptors),
            channel_descriptors=deepcopy(self.channel_descriptors),
            time_descriptors=deepcopy(self.time_descriptors)
        )

    def split_obs(self, by):
        """ Returns a list TemporalDataset splited by obs

        Args:
            by(String): the descriptor by which the splitting is made

        Returns:
            list of TemporalDataset, splitted by the selected obs_descriptor
        """
        unique_values, inverse = get_unique_inverse(self.obs_descriptors[by])
        dataset_list = []
        for i_v, _ in enumerate(unique_values):
            selection = np.where(inverse == i_v)[0]
            measurements = self.measurements[selection, :, :]
            descriptors = self.descriptors
            obs_descriptors = subset_descriptor(
                self.obs_descriptors, selection)
            channel_descriptors = self.channel_descriptors
            time_descriptors = self.time_descriptors
            dataset = TemporalDataset(
                measurements=measurements,
                descriptors=descriptors,
                obs_descriptors=obs_descriptors,
                channel_descriptors=channel_descriptors,
                time_descriptors=time_descriptors,
                check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def split_channel(self, by):
        """ Returns a list of TemporalDataset split by channels

        Args:
            by(String): the descriptor by which the splitting is made

        Returns:
            list of TemporalDataset,
                split by the selected channel_descriptor
        """
        unique_values, inverse = get_unique_inverse(self.channel_descriptors[by])
        dataset_list = []
        for i_v, v in enumerate(unique_values):
            selection = np.where(inverse == i_v)[0]
            measurements = self.measurements[:, selection, :]
            descriptors = self.descriptors.copy()
            descriptors[by] = v
            obs_descriptors = self.obs_descriptors
            channel_descriptors = subset_descriptor(
                self.channel_descriptors, selection)
            time_descriptors = self.time_descriptors
            dataset = TemporalDataset(
                measurements=measurements,
                descriptors=descriptors,
                obs_descriptors=obs_descriptors,
                channel_descriptors=channel_descriptors,
                time_descriptors=time_descriptors,
                check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def split_time(self, by):
        """ Returns a list TemporalDataset splited by time

        Args:
            by(String): the descriptor by which the splitting is made

        Returns:
            list of TemporalDataset,  splitted by the selected time_descriptor
        """

        time = get_unique_unsorted(self.time_descriptors[by])
        dataset_list = []
        for v in time:
            selection = [i for i, val in enumerate(self.time_descriptors[by])
                         if val == v]
            measurements = self.measurements[:, :, selection]
            descriptors = self.descriptors
            obs_descriptors = self.obs_descriptors
            channel_descriptors = self.channel_descriptors
            time_descriptors = subset_descriptor(
                self.time_descriptors, selection)
            dataset = TemporalDataset(
                measurements=measurements,
                descriptors=descriptors,
                obs_descriptors=obs_descriptors,
                channel_descriptors=channel_descriptors,
                time_descriptors=time_descriptors,
                check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def bin_time(self, by, bins):
        """ Returns an object TemporalDataset with time-binned data.

        Args:
            bins(array-like): list of bins, with bins[i] containing the vector
                of time-points for the i-th bin

        Returns:
            a single TemporalDataset object
                Data is averaged within time-bins.
                'time' descriptor is set to the average of the
                binned time-points.
        """

        time = self.time_descriptors[by]
        n_bins = len(bins)

        binned_measurements = np.zeros((self.n_obs, self.n_channel, n_bins))
        binned_time = np.zeros(n_bins)

        for t in range(n_bins):
            t_idx = np.isin(time, bins[t])
            binned_measurements[:, :, t] = np.mean(
                self.measurements[:, :, t_idx], axis=2)
            binned_time[t] = np.mean(time[t_idx])

        time_descriptors = self.time_descriptors.copy()
        time_descriptors[by] = binned_time

        # adding the bins as an additional descriptor currently
        # does not work because of check_descriptor_length which transforms
        # it into a numpy.array.
        # time_descriptors['bins'] = [x for x in bins]
        time_descriptors['bins'] = [
            np.array2string(x, precision=2, separator=',')
            for x in bins]

        dataset = TemporalDataset(
            measurements=binned_measurements,
            descriptors=self.descriptors,
            obs_descriptors=self.obs_descriptors,
            channel_descriptors=self.channel_descriptors,
            time_descriptors=time_descriptors)
        return dataset

    def subset_obs(self, by, value):
        """ Returns a subsetted TemporalDataset defined by certain obs value

        Args:
            by(String): the descriptor by which the subset selection
                is made from obs dimension
            value:      the value by which the subset selection is made
                from obs dimension

        Returns:
            TemporalDataset, with subset defined by the selected obs_descriptor

        """
        selection = num_index(self.obs_descriptors[by], value)
        measurements = self.measurements[selection, :, :]
        descriptors = self.descriptors
        obs_descriptors = subset_descriptor(
            self.obs_descriptors, selection)
        channel_descriptors = self.channel_descriptors
        time_descriptors = self.time_descriptors
        dataset = TemporalDataset(
            measurements=measurements,
            descriptors=descriptors,
            obs_descriptors=obs_descriptors,
            channel_descriptors=channel_descriptors,
            time_descriptors=time_descriptors)
        return dataset

    def subset_channel(self, by, value):
        """ Returns a subsetted TemporalDataset defined by
        a certain channel descriptor value

        Args:
            by(String): the descriptor by which the subset selection is
                made from channel dimension
            value:      the value by which the subset selection is made
                from channel dimension

        Returns:
            TemporalDataset,
            with subset defined by the selected channel_descriptor

        """
        selection = num_index(self.channel_descriptors[by], value)
        measurements = self.measurements[:, selection]
        descriptors = self.descriptors
        obs_descriptors = self.obs_descriptors
        channel_descriptors = subset_descriptor(
            self.channel_descriptors, selection)
        time_descriptors = self.time_descriptors
        dataset = TemporalDataset(
            measurements=measurements,
            descriptors=descriptors,
            obs_descriptors=obs_descriptors,
            channel_descriptors=channel_descriptors,
            time_descriptors=time_descriptors)
        return dataset

    def subset_time(self, by, t_from, t_to):
        """ Returns a subsetted TemporalDataset
        with time between t_from and t_to

        Args:
            by(String): the descriptor by which the subset selection is
                made from channel dimension
            t_from: time-point from which onwards data should be subsetted
            t_to: time-point until which data should be subsetted

        Returns:
            TemporalDataset
                with subset defined by the selected time_descriptor

        """

        time = get_unique_unsorted(self.time_descriptors[by])
        sel_time = [t for t in time if t_from <= t <= t_to]

        selection = num_index(self.time_descriptors[by], sel_time)
        measurements = self.measurements[:, :, selection]
        descriptors = self.descriptors
        obs_descriptors = self.obs_descriptors
        channel_descriptors = self.channel_descriptors
        time_descriptors = subset_descriptor(
            self.time_descriptors, selection)
        dataset = TemporalDataset(
            measurements=measurements,
            descriptors=descriptors,
            obs_descriptors=obs_descriptors,
            channel_descriptors=channel_descriptors,
            time_descriptors=time_descriptors)
        return dataset

    def sort_by(self, by):
        """ sorts the dataset by a given observation descriptor

        Args:
            by(String): the descriptor by which the dataset shall be sorted

        Returns:
            ---

        """
        desc = self.obs_descriptors[by]
        order = np.argsort(desc)
        self.measurements = self.measurements[order]
        self.obs_descriptors = subset_descriptor(self.obs_descriptors, order)

    def frame(self, descriptor: str, include_all_zeros: bool = True,
              all_c_scale: Optional[float] = 1.0, noise: Optional[ndarray] = None,
              labels: Optional[tuple] = None) -> Dataset:
        """Not supported for data over time

        Raises:
            NotImplementedError: always
        """
        raise NotImplementedError(
            'frame() is not supported for TemporalDataset; convert to a Dataset first')

    def time_as_channels(self) -> Dataset:
        """Converts this to a standard Dataset "long format",
        where timepoints are represented as additional channels.

        Args:
            by (str): the descriptor which indicates the time dimension in
                the time_descriptor.

        Returns:
            Dataset
        """
        n_obs, n_chans, n_tps = self.measurements.shape
        old_chn_des = self.channel_descriptors
        chn_des = {k: np.repeat(v, n_tps) for (k, v) in old_chn_des.items()}
        for k, v in self.time_descriptors.items():
            chn_des[k] = np.tile(v, n_chans)
        return Dataset(
            measurements=self.measurements.reshape(n_obs, -1),
            descriptors=deepcopy(self.descriptors),
            obs_descriptors=deepcopy(self.obs_descriptors),
            channel_descriptors=chn_des
        )

    def time_as_observations(self, by='time') -> Dataset:
        """Converts this to a standard Dataset "long format",
        where timepoints are represented as additional observations.

        Args:
            by (str): the descriptor which indicates the time dimension in
                the time_descriptor.

        Returns:
            Dataset
        """
        time = get_unique_unsorted(self.time_descriptors[by])

        descriptors = self.descriptors
        channel_descriptors = self.channel_descriptors.copy()

        measurements = np.empty([0, self.n_channel])
        obs_descriptors = dict.fromkeys(self.obs_descriptors, [])

        for key in self.time_descriptors:
            obs_descriptors[key] = np.array([])

        for v in time:
            selection = [i for i, val in enumerate(self.time_descriptors[by])
                         if val == v]

            measurements = np.concatenate((
                measurements, self.measurements[:, :, selection].squeeze()),
                axis=0)

            for key in self.obs_descriptors:
                obs_descriptors[key] = np.concatenate((
                    obs_descriptors[key], self.obs_descriptors[key].copy()),
                    axis=0)

            for key in self.time_descriptors:
                obs_descriptors[key] = np.concatenate((
                    obs_descriptors[key], np.repeat(
                        [self.time_descriptors[key][s]
                         for s in selection],
                        self.n_obs)),
                    axis=0)

        dataset = Dataset(measurements=measurements,
                          descriptors=descriptors,
                          obs_descriptors=obs_descriptors,
                          channel_descriptors=channel_descriptors)
        return dataset

    def convert_to_dataset(self, by):
        """ converts to Dataset long format.
            time dimension is absorbed into observation dimension

        Deprecated: Use `TemporalDataset.time_as_observations()` instead.

        Args:
            by(String): the descriptor which indicates the time dimension in
                the time_descriptor

        Returns:
            Dataset

        """
        warn('Deprecated: [TemporalDataset.convert_to_dataset()]. Replace by '
             '[TemporalDataset.time_as_observations()]', DeprecationWarning)
        return self.time_as_observations(by)

    def to_dict(self):
        """ Generates a dictionary which contains the information to
        recreate the TemporalDataset object. Used for saving to disc

        Returns:
            data_dict(dict): dictionary with TemporalDataset information

        """
        data_dict = {}
        data_dict['measurements'] = self.measurements
        data_dict['descriptors'] = self.descriptors
        data_dict['obs_descriptors'] = self.obs_descriptors
        data_dict['channel_descriptors'] = self.channel_descriptors
        data_dict['time_descriptors'] = self.time_descriptors
        data_dict['type'] = type(self).__name__
        return data_dict


def load_dataset(filename, file_type=None):
    """ loads a Dataset object from disc

    Args:
        filename(String): path to file to load

    """
    if file_type is None:
        if isinstance(filename, str):
            if filename[-4:] == '.pkl':
                file_type = 'pkl'
            elif filename[-3:] == '.h5' or filename[-4:] == 'hdf5':
                file_type = 'hdf5'
    if file_type == 'hdf5':
        data_dict = read_dict_hdf5(filename)
    elif file_type == 'pkl':
        data_dict = read_dict_pkl(filename)
    else:
        raise ValueError('filetype not understood')
    return dataset_from_dict(data_dict)


def dataset_from_dict(data_dict):
    """ regenerates a Dataset object from the dictionary representation

    Currently this function works for Dataset, DatasetBase,
    FramedDataset, and TemporalDataset objects

    Args:
        data_dict(dict): the dictionary representation

    Returns:
        data(Dataset): the regenerated Dataset

    """
    if data_dict['type'] == 'Dataset':
        data = Dataset(
            data_dict['measurements'],
            descriptors=data_dict['descriptors'],
            obs_descriptors=data_dict['obs_descriptors'],
            channel_descriptors=data_dict['channel_descriptors'])
    elif data_dict['type'] == 'FramedDataset':
        data = FramedDataset._from_parts(
            data_dict['measurements'], data_dict['descriptors'],
            data_dict['obs_descriptors'], data_dict['channel_descriptors'])
    elif data_dict['type'] == 'DatasetBase':
        data = DatasetBase(
            data_dict['measurements'],
            descriptors=data_dict['descriptors'],
            obs_descriptors=data_dict['obs_descriptors'],
            channel_descriptors=data_dict['channel_descriptors'])
    elif data_dict['type'] == 'TemporalDataset':
        data = TemporalDataset(
            data_dict['measurements'],
            descriptors=data_dict['descriptors'],
            obs_descriptors=data_dict['obs_descriptors'],
            channel_descriptors=data_dict['channel_descriptors'],
            time_descriptors=data_dict['time_descriptors'])
    else:
        raise ValueError('type of Dataset not recognized')
    return data


def merge_subsets(dataset_list):
    """
    Generate a dataset object from a list of smaller dataset objects
    (e.g., as generated by the subset_* methods). Assumes that descriptors,
    channel descriptors and number of channels per observation match.

    Deprecated. Use `rsatoolbox.data.ops.merge_datasets` instead.

    Args:
        dataset_list (list):
            List containing rsatoolbox datasets

    Returns:
        merged_dataset (Dataset):
            rsatoolbox dataset created from all datasets in dataset_list
    """
    warn('Deprecated: [rsatoolbox.data.dataset.merge_subsets()]. Replace by '
         '[rsatoolbox.data.ops.merge_datasets()]', DeprecationWarning)
    return merge_datasets(dataset_list)


class FramedDataset(Dataset):
    """
    FramedDataset with added functionality for running framed RSA analyses. Automatically inserts all-zero
    and all-c vectors with specified options. A cond_descriptor must be provided to indicate which
    obs_descriptor delineates conditions in subsequent RSA analyses; the all-zero and all-c vectors will then
    be inserted for each combination of values of the other obs_descriptors that occurs in the data (e.g., for each
    crossvalidation fold). Subsetting or splitting channels slices the precision matrix and keeps the
    stored all-c values without rescaling them. Include a noise precision matrix to scale the all-c based on the whitened patterns.

    Args:
        measurements (numpy.ndarray): n_obs x n_channel 2d-array (before the framing patterns are added),
        descriptors (dict):           descriptors (metadata)
        obs_descriptors (dict):       observation descriptors (all
            are array-like with shape = (n_obs,...))
        channel_descriptors (dict):   channel descriptors (all are
            array-like with shape = (n_channel,...))
        cond_descriptor (str):    the obs_descriptor that delineates conditions in subsequent RSA analyses.
            When framing patterns are added, its values are stored as strings (e.g. select with
            subset_obs('stim', '2'), not 2), and conditions are ordered alphabetically as calc_rdm orders them.
        include_all_zeros (bool):        whether to add all-zero vectors to the dataset (default: True)
        all_c_scale (float or None):     the scaling factor the all-c vector to be inserted; this is the ratio
            of the norm of the all-c vector to the mean norm of the stimulus vectors. Put None to omit this vector.
        noise (np.ndarray): channel-by-channel noise precision matrix (inverse covariance), as for the noise
            argument of calc_rdm; used to whiten the patterns when scaling the all-c (default: identity matrix)
            (n_channel x n_channel)
        check_dims (bool):          whether to check the dimensions of the descriptors (default: True)


    Returns:
        FramedDataset object
    """

    def __init__(self,
                 measurements,
                 descriptors=None,
                 obs_descriptors=None,
                 channel_descriptors=None,
                 cond_descriptor=None,
                 include_all_zeros=True,
                 all_c_scale=1.0,
                 noise=None,
                 check_dims=True):

        measurements = np.asarray(measurements)
        if measurements.ndim != 2:
            raise AttributeError(
                "measurements must be in dimension n_obs x n_channel")
        if (cond_descriptor is None) or (obs_descriptors is None) or (cond_descriptor not in obs_descriptors):
            raise ValueError("A cond_descriptor must be provided; this should be the obs_descriptor that will "
                             "be used to define experimental conditions in subsequent RSA analyses.")
        if noise is None:
            noise = np.eye(measurements.shape[1])
        elif (type(noise) is not np.ndarray) or (noise.shape != (measurements.shape[1], measurements.shape[1])):
            raise ValueError("Noise must be a np.ndarray with shape (n_channel x n_channel), or "
                             "None for identity matrix.")

        n_obs_orig, self.n_channel = measurements.shape

        if check_dims:
            check_descriptor_length_error(obs_descriptors,
                                          "obs_descriptors",
                                          n_obs_orig
                                          )
            check_descriptor_length_error(channel_descriptors,
                                          "channel_descriptors",
                                          self.n_channel
                                          )

        # One all-zero and one all-c pattern per combination of the other obs_descriptors (e.g. per fold).
        combos = _framing_combinations(obs_descriptors, cond_descriptor)
        n_combs = len(combos)
        measurements_list = []
        labels = []
        if include_all_zeros:  # all-zeros inserted as the first patterns
            measurements_list.append(np.zeros((n_combs, self.n_channel)))
            labels.append('all_z')
        measurements_list.append(measurements)
        labels.append(None)
        if all_c_scale is not None:  # tune the value of c, insert as the last patterns
            c_val = _all_c_value(measurements, noise, all_c_scale)
            measurements_list.append(c_val * np.ones((n_combs, self.n_channel)))
            labels.append('all_c')

        self.measurements = np.vstack(measurements_list)
        self.n_obs = self.measurements.shape[0]  # includes the framing patterns
        self.obs_descriptors = _framed_obs_descriptors(obs_descriptors, cond_descriptor, combos, labels)
        descriptors = dict(parse_input_descriptor(descriptors))
        descriptors['noise'] = [noise]  # wrapped: dataset descriptors become length-1 rdm_descriptors
        descriptors['is_framed'] = True
        descriptors['cond_descriptor'] = cond_descriptor
        descriptors['all_c_scale'] = all_c_scale
        descriptors['include_all_zeros'] = include_all_zeros
        descriptors['include_all_c'] = all_c_scale is not None
        descriptors['n_framing_patterns'] = int(include_all_zeros) + int(all_c_scale is not None)
        self.descriptors = descriptors
        self.channel_descriptors = parse_input_descriptor(channel_descriptors)

    @classmethod
    def _from_parts(cls, measurements, descriptors, obs_descriptors, channel_descriptors,
                    check_dims=True, channel_indices=None):
        """Restore stored rows without inserting or rescaling frames."""
        data = cls.__new__(cls)
        descriptors = descriptors.copy()
        noise = descriptors['noise'][0]
        if channel_indices is not None:
            noise = noise[np.ix_(channel_indices, channel_indices)]
        descriptors['noise'] = [noise]
        conditions = obs_descriptors[descriptors['cond_descriptor']]
        # With framing disabled, reserved names can be ordinary conditions.
        for flag, label in [('include_all_zeros', 'all_z'), ('include_all_c', 'all_c')]:
            descriptors[flag] = bool(descriptors[flag]) and label in conditions
        descriptors['n_framing_patterns'] = (int(descriptors['include_all_zeros'])
                                             + int(descriptors['include_all_c']))
        Dataset.__init__(data, measurements, descriptors, obs_descriptors,
                         channel_descriptors, check_dims=check_dims)
        return data

    def sort_by(self, by):
        """Sort stored observations in place and return this framed dataset."""
        super().sort_by(by)
        return self

    def _split_stored_rows(self, split_method, *by):
        """Split and merge ordinary rows before recomputing each half's frame flags."""
        stored = Dataset(self.measurements, self.descriptors, self.obs_descriptors,
                         self.channel_descriptors, check_dims=False)
        return tuple(self._from_parts(part.measurements, part.descriptors,
                                      part.obs_descriptors, part.channel_descriptors)
                     for part in split_method(stored, *by))

    def odd_even_split(self, obs_desc):
        return self._split_stored_rows(Dataset.odd_even_split, obs_desc)

    def nested_odd_even_split(self, l1_obs_desc, l2_obs_desc):
        return self._split_stored_rows(Dataset.nested_odd_even_split, l1_obs_desc, l2_obs_desc)

    def get_sigmak(self, from_data=False, cv_desc=None):
        """Returns the sigma_k matrix for this dataset; if from_data is False, this will be the identity matrix
        with the rows/columns corresponding to the all-zero and all-c patterns set to zero. If set to true,
        sigma_k will be estimated from the data, and a cv_descriptor must be provided."""
        if not from_data:
            framed_inds, n_cond = self._get_framed_inds()
            sigma_k = np.eye(n_cond)
            sigma_k[framed_inds, framed_inds] = 0
        else:
            if cv_desc is None:
                raise ValueError("If estimating sigma_k from data, a cv_descriptor must be provided.")
            sigma_k = sigmak_from_measurements(self,
                                               self.descriptors['cond_descriptor'],
                                               cv_desc,
                                               self.descriptors['noise'][0])
        return sigma_k

    def get_framed_rdm_mask(self):
        """Returns a binary np.ndarray mask with 1 for all RDM entries involving the all-zeros or all-c, and
        0 otherwise, with RDM entries defined by cond_descriptor. This is useful when using
        whitened RDM comparators in case we wish to only use the distances involving the framed patterns
        when computing V."""
        framed_inds, n_cond = self._get_framed_inds()
        mask = np.zeros((n_cond, n_cond))
        mask[framed_inds, :] = mask[:, framed_inds] = 1
        return mask

    def _get_framed_inds(self):
        """Utility function for getting the indices corresponding to the framing patterns; returns n_cond
        as well for convenience. Conditions are in sorted order, matching the RDMs returned by calc_rdm."""
        framed_inds = []
        cond_order = list(np.unique(self.obs_descriptors[self.descriptors['cond_descriptor']]))
        if self.descriptors['include_all_zeros']:
            framed_inds.append(cond_order.index('all_z'))
        if self.descriptors['include_all_c']:
            framed_inds.append(cond_order.index('all_c'))
        return framed_inds, len(cond_order)


def _frame_labels(values: ndarray, labels: Optional[tuple]) -> tuple[ndarray, dict]:
    """The condition labels and the labels of the frame patterns (see Dataset.frame)

    Returns the condition labels (integers as int64) and a dict with the labels
    for 'all_z' and 'all_c'.
    """
    if values.ndim != 1 or values.dtype.kind not in 'iuU':
        raise ValueError('The condition descriptor must hold one integer or string label '
                         f'per observation, not an array of {values.dtype} with shape '
                         f'{values.shape}')
    is_str = values.dtype.kind == 'U'
    if not is_str:
        values = values.astype(np.int64)
    if labels is None:
        top = np.iinfo(np.int64).max
        labels = ('all_z', 'all_c') if is_str else (top - 1, top)
    elif not all(isinstance(label, str) if is_str
                 else isinstance(label, (int, np.integer)) and not isinstance(label, bool)
                 for label in labels):
        raise ValueError(f'The frame labels {labels} must be of the same type as the '
                         'condition labels')
    if np.isin(np.array(labels), values).any():
        raise ValueError(f'The frame labels {labels} are already used as condition labels')
    return values, dict(zip(['all_z', 'all_c'], labels))


def _framing_combinations(obs_descriptors, cond_descriptor):
    """Returns the combinations of the non-condition obs_descriptors that occur in the data, in order of
    first appearance, as a list of tuples (one value per non-condition descriptor). Only observed
    combinations are used, so no framing pattern is created for e.g. a run/fold pair that does not exist.
    With no other descriptors there is a single empty combination, i.e. one copy of each framing pattern."""
    other_descriptors = [key for key in obs_descriptors if key != cond_descriptor]
    columns = [[_hashable(v) for v in np.asarray(obs_descriptors[key]).tolist()] for key in other_descriptors]
    if not columns:
        return [()]
    return list(dict.fromkeys(zip(*columns)))


def _hashable(value):
    """Turns the nested lists of a multi-column descriptor row into tuples so it can be a dict key."""
    return tuple(_hashable(v) for v in value) if isinstance(value, list) else value


def _all_c_value(measurements, noise, all_c_scale):
    """Value c of the all-c pattern: its whitened norm is all_c_scale times the mean whitened norm of
    the original patterns."""
    noise_sqrt = np.real(sqrtm(noise))
    mean_norm = np.mean(np.linalg.norm(measurements @ noise_sqrt, axis=1))
    return mean_norm * all_c_scale / np.linalg.norm(np.ones(measurements.shape[1]) @ noise_sqrt)


def _framed_obs_descriptors(obs_descriptors, cond_descriptor, combos, labels):
    """Builds new obs_descriptors with the framing patterns' entries inserted, without changing the input.

    labels lists the blocks of measurements in order: a framing label ('all_z' or 'all_c') for a block of
    len(combos) framing patterns, or None for the original observations. The condition descriptor is
    converted to strings, because numpy cannot hold the original values and the framing labels in one
    array in a way that np.unique can still sort."""
    cond_values = obs_descriptors[cond_descriptor]
    cond = np.asarray(cond_values)
    if cond.ndim == 2 and cond.shape[1] == 1:  # a single column, e.g. shape (n_obs, 1)
        cond = cond[:, 0]
        cond_values = [row[0] for row in cond_values]
    elif cond.ndim != 1:
        raise ValueError("The cond_descriptor must have one label per observation.")
    as_str = any(label is not None for label in labels)  # keep the original labels when nothing is added
    stored = cond.astype(str) if as_str else cond  # the condition labels exactly as they will be stored
    if as_str and np.isin(['all_z', 'all_c'], stored).any():
        raise ValueError("The cond_descriptor values 'all_z' and 'all_c' are reserved for the framing patterns.")
    # compare with the values as given: np.asarray already turns a list like [1, '1'] into ['1', '1']
    # the original and stored labels must correspond one to one
    orig = [_hashable(v) for v in (cond_values.tolist() if isinstance(cond_values, np.ndarray) else cond_values)]
    stored_list = [_hashable(v) for v in stored.tolist()]
    n_pairs = len(set(zip(orig, stored_list)))
    if not n_pairs == len(set(orig)) == len(set(stored_list)):
        raise ValueError("cond_descriptor values do not map one to one onto their stored labels "
                         "(e.g. 1 and '1', or 1 and 1.0).")
    other_descriptors = [key for key in obs_descriptors if key != cond_descriptor]
    n_combs = len(combos)
    new_obs = {}
    for key, values in obs_descriptors.items():
        values = np.asarray(values)
        blocks = []
        for label in labels:
            if label is None:
                blocks.append(stored if key == cond_descriptor else values)
            elif key == cond_descriptor:
                blocks.append(np.array([label] * n_combs))
            else:
                i_desc = other_descriptors.index(key)
                blocks.append(np.array([combo[i_desc] for combo in combos], dtype=values.dtype))
        new_obs[key] = np.concatenate(blocks)
    return new_obs
