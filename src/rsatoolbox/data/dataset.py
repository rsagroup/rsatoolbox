#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Definition of RSA Dataset class and TemporalDataset

@author: baihan, jdiedrichsen, bpeters, adkipnis
"""

from __future__ import annotations
from typing import Any, Dict, IO, List, Optional, Tuple, Union
from warnings import warn
from copy import deepcopy
import numpy as np
from itertools import product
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
    """Dataset class is a standard version of DatasetBase.

    It contains one data set - or multiple data sets with the same structure.

    Args:
        measurements (np.ndarray): n_obs x n_channel 2d-array.
        descriptors (dict, optional): descriptors (metadata).
            Default is None.
        obs_descriptors (dict, optional): observation descriptors (all
            are array-like with shape = (n_obs,...)). Default is None.
        channel_descriptors (dict, optional): channel descriptors (all are
            array-like with shape = (n_channel,...)). Default is None.
        check_dims (bool, optional): whether to check that the descriptor
            lengths match the measurements. Default is True.
    """

    def __eq__(self, other: object) -> bool:
        """Test for equality.

        This magic method gets called when you compare two
        Datasets objects: `ds1 == ds2`.
        True if the objects are of the same type, and
        measurements and descriptors are equal.

        Args:
            other (Dataset): The second Dataset to compare to.

        Returns:
            bool: True if the objects' properties are equal.
        """
        if isinstance(other, Dataset):
            return all([
                np.all(self.measurements == other.measurements),
                self.descriptors == other.descriptors,
                desc_eq(self.obs_descriptors, other.obs_descriptors),
                desc_eq(self.channel_descriptors, other.channel_descriptors),
            ])
        return False

    def copy(self) -> Dataset:
        """Return a copy of this object, with all properties equal to the original's.

        Returns:
            Dataset: Value copy.
        """
        return Dataset(
            measurements=self.measurements.copy(),
            descriptors=deepcopy(self.descriptors),
            obs_descriptors=deepcopy(self.obs_descriptors),
            channel_descriptors=deepcopy(self.channel_descriptors)
        )

    def split_obs(self, by: str) -> List[Dataset]:
        """Returns a list of Datasets split by obs.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[Dataset]: list of Datasets, split by the selected
            obs_descriptor.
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
            dataset = Dataset(measurements=measurements,
                              descriptors=descriptors,
                              obs_descriptors=obs_descriptors,
                              channel_descriptors=channel_descriptors,
                              check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def split_channel(self, by: str) -> List[Dataset]:
        """Returns a list of Datasets split by channels.

        Args:
            by (str): the descriptor by which the split is done.

        Returns:
            List[Dataset]: list of Datasets, split by the selected
            channel_descriptor.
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
            dataset = Dataset(measurements=measurements,
                              descriptors=descriptors,
                              obs_descriptors=obs_descriptors,
                              channel_descriptors=channel_descriptors,
                              check_dims=False)
            dataset_list.append(dataset)
        return dataset_list

    def subset_obs(self, by: str, value: Any) -> Dataset:
        """Returns a subsetted Dataset defined by certain obs value.

        Args:
            by (str): the descriptor by which the subset selection
                is made from obs dimension.
            value (Any): the value (or list of values) by which the subset
                selection is made from obs dimension.

        Returns:
            Dataset: Dataset with subset defined by the selected
            obs_descriptor.
        """
        selection = num_index(self.obs_descriptors[by], value)
        measurements = self.measurements[selection, :]
        descriptors = self.descriptors
        obs_descriptors = subset_descriptor(
            self.obs_descriptors, selection)
        channel_descriptors = self.channel_descriptors
        dataset = Dataset(measurements=measurements,
                          descriptors=descriptors,
                          obs_descriptors=obs_descriptors,
                          channel_descriptors=channel_descriptors)
        return dataset

    def subset_channel(self, by: str, value: Any) -> Dataset:
        """Returns a subsetted Dataset defined by certain channel value.

        Args:
            by (str): the descriptor by which the subset selection is
                made from channel dimension.
            value (Any): the value (or list of values) by which the subset
                selection is made from channel dimension.

        Returns:
            Dataset: Dataset with subset defined by the selected
            channel_descriptor.
        """
        selection = num_index(self.channel_descriptors[by], value)
        measurements = self.measurements[:, selection]
        descriptors = self.descriptors
        obs_descriptors = self.obs_descriptors
        channel_descriptors = subset_descriptor(
            self.channel_descriptors, selection)
        dataset = Dataset(measurements=measurements,
                          descriptors=descriptors,
                          obs_descriptors=obs_descriptors,
                          channel_descriptors=channel_descriptors)
        return dataset

    def sort_by(self, by: str) -> None:
        """Sorts the dataset in place by a given observation descriptor.

        Args:
            by (str): the descriptor by which the dataset shall be sorted.
        """
        desc = self.obs_descriptors[by]
        order = np.argsort(desc, kind='stable')
        self.measurements = self.measurements[order]
        self.obs_descriptors = subset_descriptor(self.obs_descriptors, order)

    def get_measurements(self) -> np.ndarray:
        """Getter function for measurements.

        Returns:
            np.ndarray: a copy of the measurements.
        """
        return self.measurements.copy()

    def get_measurements_tensor(self, by: str) -> Tuple[np.ndarray, np.ndarray]:
        """Returns a tensor version of the measurements array.

        The measurements are split by an observation descriptor. This
        procedure will keep the order of measurements the same as it is in
        the dataset.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            tuple: (measurements_tensor, unique_values)
                measurements_tensor (np.ndarray): n_obs_by x n_channel x
                n_obs_rest 3d-array, where n_obs_by is the number of unique
                values that the obs_descriptor "by" takes, and n_obs_rest is
                the remaining number of observations per unique instance
                of "by".
                unique_values (np.ndarray): the unique values of the
                obs_descriptor "by" in order of appearance.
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

    def odd_even_split(self, obs_desc: str) -> Tuple[Dataset, Dataset]:
        """Perform a simple odd-even split on an rsatoolbox dataset.

        The dataset will be partitioned into n different datasets, where n
        is the number of distinct values on dataset.obs_descriptors[obs_desc].
        The resulting list will be split into odd and even (index) subset.
        The datasets contained in these subsets will then be merged.

        Args:
            obs_desc (str): Observation descriptor, basis for partitioning
                (must be contained in keys of dataset.obs_descriptors).

        Returns:
            tuple: (odd_split, even_split)
                odd_split (Dataset): subset of the Dataset with odd
                list-indices after partitioning according to obs_desc.
                even_split (Dataset): subset of the Dataset with even
                list-indices after partitioning according to obs_desc.
        """
        assert obs_desc in self.obs_descriptors.keys(), \
            "obs_desc must be contained in keys of dataset.obs_descriptors"
        ds_part = self.split_obs(obs_desc)
        odd_list = ds_part[0::2]
        even_list = ds_part[1::2]
        odd_split = merge_datasets(odd_list)
        even_split = merge_datasets(even_list)
        return odd_split, even_split

    def nested_odd_even_split(self, l1_obs_desc: str,
                              l2_obs_desc: str) -> Tuple[Dataset, Dataset]:
        """Nested version of odd_even_split.

        The dataset is first partitioned according to the l1_obs_desc and
        each partition is again partitioned according to the l2_obs_desc
        (after which the actual oe-split occurs).

        Useful for balancing, especially if the order of your measurements is
        inconsistent, or if the two descriptors are not orthogonalized. It's
        advised to apply .sort_by(l2_obs_desc) to the output of this function.

        Args:
            l1_obs_desc (str): Observation descriptor, basis for level 1
                partitioning (must be contained in keys of
                dataset.obs_descriptors).
            l2_obs_desc (str): Observation descriptor, basis for level 2
                partitioning (must be contained in keys of
                dataset.obs_descriptors).

        Returns:
            tuple: (odd_split, even_split)
                odd_split (Dataset): subset of the Dataset with odd
                list-indices after partitioning.
                even_split (Dataset): subset of the Dataset with even
                list-indices after partitioning.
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
        odd_split = merge_datasets(odd_list)
        even_split = merge_datasets(even_list)
        return odd_split, even_split

    @staticmethod
    def from_df(df: DataFrame,
                channels: Optional[List] = None,
                channel_descriptor: Optional[str] = None) -> Dataset:
        """Create a Dataset from a Pandas DataFrame.

        Float columns are interpreted as channels, and their names stored as a
        channel descriptor "name".
        Columns of any other datatype will be interpreted as observation
        descriptors, unless they have the same value throughout,
        in which case they will be interpreted as Dataset descriptor.

        Args:
            df (DataFrame): a long-format DataFrame.
            channels (List, optional): list of column names to interpret as
                channels. Default is None, which considers all float columns
                channels.
            channel_descriptor (str, optional): Name of the channel descriptor
                to create on the Dataset which contains the column names.
                Default is None, which uses "name".

        Returns:
            Dataset: Dataset representing the data from the DataFrame.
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
        """Returns a Pandas DataFrame representing this Dataset.

        Channels, observation descriptors and Dataset descriptors make up the
        columns. Rows represent observations.

        Note that channel descriptors beyond the one used for the column names
        will not be represented.

        Args:
            channel_descriptor (str, optional): Which channel descriptor to
                use to label the data columns in the Dataframe. Default is
                None, which uses the first channel descriptor.

        Returns:
            DataFrame: A pandas DataFrame representing the Dataset.
        """
        desc = channel_descriptor or list(self.channel_descriptors.keys())[0]
        ch_names = self.channel_descriptors[desc]
        df = DataFrame(self.measurements, columns=ch_names)
        all_descriptors = {**self.obs_descriptors, **self.descriptors}
        for dname, dval in all_descriptors.items():
            df[dname] = dval
        return df


class TemporalDataset(Dataset):
    """TemporalDataset for spatio-temporal datasets.

    Args:
        measurements (np.ndarray): n_obs x n_channel x time 3d-array.
        descriptors (dict, optional): descriptors (metadata).
            Default is None.
        obs_descriptors (dict, optional): observation descriptors (all
            are array-like with shape = (n_obs,...)). Default is None.
        channel_descriptors (dict, optional): channel descriptors (all are
            array-like with shape = (n_channel,...)). Default is None.
        time_descriptors (dict, optional): time descriptors (all are
            array-like with shape = (n_time,...)).
            time_descriptors needs to contain one key 'time' that
            specifies the time-coordinate. Default is None, in which case
            'time' is set as (0, 1, ..., n_time-1).
        check_dims (bool, optional): whether to check that the descriptor
            lengths match the measurements. Default is True.

    Attributes:
        n_time (int): number of time points.
        time_descriptors (dict): time descriptors.

    Raises:
        AttributeError: when measurements is not a 3d-array.
    """

    def __init__(self, measurements: np.ndarray,
                 descriptors: Optional[Dict] = None,
                 obs_descriptors: Optional[Dict] = None,
                 channel_descriptors: Optional[Dict] = None,
                 time_descriptors: Optional[Dict] = None,
                 check_dims: bool = True) -> None:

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
        """Test for equality.

        Args:
            other (TemporalDataset): The second TemporalDataset to compare to.

        Returns:
            bool: True if the objects' properties are equal.
        """
        if isinstance(other, TemporalDataset):
            return all([
                np.all(self.measurements == other.measurements),
                self.descriptors == other.descriptors,
                desc_eq(self.obs_descriptors, other.obs_descriptors),
                desc_eq(self.channel_descriptors, other.channel_descriptors),
                desc_eq(self.time_descriptors, other.time_descriptors)
            ])
        return False

    def __str__(self) -> str:
        """Defines the output of print."""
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
        """Return a copy of this object, with all properties equal to the original's.

        Returns:
            TemporalDataset: Value copy.
        """
        return TemporalDataset(
            measurements=self.measurements.copy(),
            descriptors=deepcopy(self.descriptors),
            obs_descriptors=deepcopy(self.obs_descriptors),
            channel_descriptors=deepcopy(self.channel_descriptors),
            time_descriptors=deepcopy(self.time_descriptors)
        )

    def split_obs(self, by: str) -> List[TemporalDataset]:
        """Returns a list of TemporalDatasets split by obs.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[TemporalDataset]: list of TemporalDatasets, split by the
            selected obs_descriptor.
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

    def split_channel(self, by: str) -> List[TemporalDataset]:
        """Returns a list of TemporalDatasets split by channels.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[TemporalDataset]: list of TemporalDatasets, split by the
            selected channel_descriptor.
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

    def split_time(self, by: str) -> List[TemporalDataset]:
        """Returns a list of TemporalDatasets split by time.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[TemporalDataset]: list of TemporalDatasets, split by the
            selected time_descriptor.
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

    def bin_time(self, by: str, bins: List[np.ndarray]) -> TemporalDataset:
        """Returns an object TemporalDataset with time-binned data.

        Data is averaged within time-bins. The 'by' time descriptor is set
        to the average of the binned time-points.

        Args:
            by (str): the time descriptor by which the binning is made.
            bins (List[np.ndarray]): list of bins, with bins[i] containing
                the vector of time-points for the i-th bin.

        Returns:
            TemporalDataset: a single TemporalDataset object with the
            time-binned data.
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

    def subset_obs(self, by: str, value: Any) -> TemporalDataset:
        """Returns a subsetted TemporalDataset defined by certain obs value.

        Args:
            by (str): the descriptor by which the subset selection
                is made from obs dimension.
            value (Any): the value (or list of values) by which the subset
                selection is made from obs dimension.

        Returns:
            TemporalDataset: TemporalDataset with subset defined by the
            selected obs_descriptor.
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

    def subset_channel(self, by: str, value: Any) -> TemporalDataset:
        """Returns a subsetted TemporalDataset defined by a channel descriptor value.

        Args:
            by (str): the descriptor by which the subset selection is
                made from channel dimension.
            value (Any): the value (or list of values) by which the subset
                selection is made from channel dimension.

        Returns:
            TemporalDataset: TemporalDataset with subset defined by the
            selected channel_descriptor.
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

    def subset_time(self, by: str, t_from: float,
                    t_to: float) -> TemporalDataset:
        """Returns a subsetted TemporalDataset with time between t_from and t_to.

        Args:
            by (str): the descriptor by which the subset selection is
                made from time dimension.
            t_from (float): time-point from which onwards data should be
                subsetted.
            t_to (float): time-point until which data should be subsetted.

        Returns:
            TemporalDataset: TemporalDataset with subset defined by the
            selected time_descriptor.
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

    def sort_by(self, by: str) -> None:
        """Sorts the dataset in place by a given observation descriptor.

        Args:
            by (str): the descriptor by which the dataset shall be sorted.
        """
        desc = self.obs_descriptors[by]
        order = np.argsort(desc)
        self.measurements = self.measurements[order]
        self.obs_descriptors = subset_descriptor(self.obs_descriptors, order)

    def time_as_channels(self) -> Dataset:
        """Converts this to a standard Dataset "long format".

        Timepoints are represented as additional channels.

        Returns:
            Dataset: Dataset with n_channel x n_time channels.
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

    def time_as_observations(self, by: str = 'time') -> Dataset:
        """Converts this to a standard Dataset "long format".

        Timepoints are represented as additional observations.

        Args:
            by (str, optional): the descriptor which indicates the time
                dimension in the time_descriptor. Default is 'time'.

        Returns:
            Dataset: Dataset with n_obs x n_time observations.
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

    def convert_to_dataset(self, by: str) -> Dataset:
        """Converts to Dataset long format.

        The time dimension is absorbed into observation dimension.

        Deprecated: Use `TemporalDataset.time_as_observations()` instead.

        Args:
            by (str): the descriptor which indicates the time dimension in
                the time_descriptor.

        Returns:
            Dataset: Dataset with n_obs x n_time observations.
        """
        warn('Deprecated: [TemporalDataset.convert_to_dataset()]. Replace by '
             '[TemporalDataset.time_as_observations()]', DeprecationWarning)
        return self.time_as_observations(by)

    def to_dict(self) -> Dict:
        """Generates a dictionary to recreate the TemporalDataset object.

        Used for saving to disc.

        Returns:
            Dict: dictionary with TemporalDataset information.
        """
        data_dict = {}
        data_dict['measurements'] = self.measurements
        data_dict['descriptors'] = self.descriptors
        data_dict['obs_descriptors'] = self.obs_descriptors
        data_dict['channel_descriptors'] = self.channel_descriptors
        data_dict['time_descriptors'] = self.time_descriptors
        data_dict['type'] = type(self).__name__
        return data_dict


def load_dataset(filename: Union[str, IO],
                 file_type: Optional[str] = None) -> DatasetBase:
    """Loads a Dataset object from disc.

    Args:
        filename (Union[str, IO]): path to file to load [or opened file].
        file_type (str, optional): 'hdf5' or 'pkl'. Default is None, in
            which case the type is inferred from the file ending.

    Returns:
        DatasetBase: the loaded Dataset.

    Raises:
        ValueError: when the file type is not understood.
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


def dataset_from_dict(data_dict: Dict) -> DatasetBase:
    """Regenerates a Dataset object from the dictionary representation.

    Currently this function works for Dataset, DatasetBase,
    and TemporalDataset objects.

    Args:
        data_dict (Dict): the dictionary representation.

    Returns:
        DatasetBase: the regenerated Dataset.

    Raises:
        ValueError: when the type of Dataset is not recognized.
    """
    if data_dict['type'] == 'Dataset':
        data = Dataset(
            data_dict['measurements'],
            descriptors=data_dict['descriptors'],
            obs_descriptors=data_dict['obs_descriptors'],
            channel_descriptors=data_dict['channel_descriptors'])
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


def merge_subsets(dataset_list: List[Dataset]) -> Dataset:
    """Generate a dataset object from a list of smaller dataset objects.

    The datasets are e.g. generated by the subset_* methods. Assumes that
    descriptors, channel descriptors and number of channels per observation
    match.

    Deprecated. Use `rsatoolbox.data.ops.merge_datasets` instead.

    Args:
        dataset_list (List[Dataset]): List containing rsatoolbox datasets.

    Returns:
        Dataset: rsatoolbox dataset created from all datasets in
        dataset_list.
    """
    warn('Deprecated: [rsatoolbox.data.dataset.merge_subsets()]. Replace by '
         '[rsatoolbox.data.ops.merge_datasets()]', DeprecationWarning)
    return merge_datasets(dataset_list)


class FramedDataset(Dataset):
    """FramedDataset with added functionality for running framed RSA analyses.

    Automatically inserts all-zero and all-c vectors with specified options.
    A cond_descriptor must be provided to indicate which obs_descriptor
    delineates conditions in subsequent RSA analyses; the all-zero and all-c
    vectors will then be inserted for each combination of values of the other
    obs_descriptors (i.e., for any possible crossvalidation fold). Include a
    noise covariance matrix to scale the all-c based on the whitened patterns.

    Args:
        measurements (np.ndarray): n_obs x n_channel 2d-array.
        descriptors (dict, optional): descriptors (metadata).
            Default is None.
        obs_descriptors (dict, optional): observation descriptors (all
            are array-like with shape = (n_obs,...)). Default is None.
        channel_descriptors (dict, optional): channel descriptors (all are
            array-like with shape = (n_channel,...)). Default is None.
        cond_descriptor (str, optional): the obs_descriptor that delineates
            conditions in subsequent RSA analyses. Must be provided; the
            default None raises a ValueError.
        include_all_zeros (bool, optional): whether to add all-zero vectors
            to the dataset. Default is True.
        all_c_scale (float, optional): the scaling factor of the all-c vector
            to be inserted; this is the ratio of the norm of the all-c vector
            to the mean norm of the stimulus vectors. Put None to omit this
            vector. Default is 1.0.
        noise (np.ndarray, optional): (n_channel x n_channel) voxel-by-voxel
            covariance matrix to be used for scaling the all-c.
            Default is None, which uses the identity matrix.
        check_dims (bool, optional): whether to check the dimensions of the
            descriptors. Default is True.

    Raises:
        AttributeError: when measurements is not a 2d-array.
        ValueError: when cond_descriptor is missing or noise is malformed.
    """

    def __init__(self,
                 measurements: np.ndarray,
                 descriptors: Optional[Dict] = None,
                 obs_descriptors: Optional[Dict] = None,
                 channel_descriptors: Optional[Dict] = None,
                 cond_descriptor: Optional[str] = None,
                 include_all_zeros: bool = True,
                 all_c_scale: Optional[float] = 1.0,
                 noise: Optional[np.ndarray] = None,
                 check_dims: bool = True) -> None:

        if measurements.ndim != 2:
            raise AttributeError(
                "measurements must be in dimension n_obs x n_channel")
        if (cond_descriptor is None) or (cond_descriptor not in obs_descriptors):
            raise ValueError("A cond_descriptor must be provided; this should be the obs_descriptor that will"
                             "be used to define experimental conditions in subsequent RSA analyses.")
        if noise is None:
            noise = np.eye(measurements.shape[1])
        elif (type(noise) is not np.ndarray) or (len(noise.shape) != 2) or (noise.shape[0] != noise.shape[1]):
            raise ValueError("Noise must be a square np.ndarray with shape (n_channel x n_channel), or "
                             "None for identity matrix.")

        self.n_obs, self.n_channel = measurements.shape  # n_obs based on original number of observations

        if check_dims:
            check_descriptor_length_error(obs_descriptors,
                                          "obs_descriptors",
                                          self.n_obs
                                          )
            check_descriptor_length_error(channel_descriptors,
                                          "channel_descriptors",
                                          self.n_channel
                                          )
        # Add the all-zero and all-c vectors.

        # Get all combinations of obs_descriptors that aren't the cond_descriptor.
        other_descriptors = [key for key in obs_descriptors.keys() if key != cond_descriptor]
        if len(other_descriptors) == 0:
            other_obs_combs = {}
            num_combs = 0
        else:
            # Make dict of lists with all combinations of other descriptors
            unique_values = {key: get_unique_unsorted(obs_descriptors[key]) for key in other_descriptors}
            combinations = list(zip(*product(*unique_values.values())))
            num_combs = len(combinations[0])
            other_obs_combs = {other_descriptors[i]: list(combinations[i]) for i in range(len(other_descriptors))}

        measurements_list = [measurements]

        if include_all_zeros:  # all-zeros inserted as the first pattern
            all_zeros_measurements = np.zeros((num_combs, measurements.shape[1]))
            measurements_list = [all_zeros_measurements, measurements]
            if isinstance(obs_descriptors[cond_descriptor], list):
                obs_descriptors[cond_descriptor] = ['all_z'] * num_combs + obs_descriptors[cond_descriptor]
            elif isinstance(obs_descriptors[cond_descriptor], np.ndarray):
                if obs_descriptors[cond_descriptor].dtype.kind in ['U', 'S']:
                    obs_descriptors[cond_descriptor] = np.concatenate(
                        (np.array(['all_z'] * num_combs), obs_descriptors[cond_descriptor]))
                elif obs_descriptors[cond_descriptor].dtype.kind in ['i', 'f']:
                    if np.all(obs_descriptors[cond_descriptor]) >= 0:
                        obs_descriptors[cond_descriptor] = np.concatenate(
                            (np.array([-1] * num_combs), obs_descriptors[cond_descriptor]))
                    else:
                        obs_descriptors[cond_descriptor] = np.concatenate(
                            (np.array([np.max(np.abs(obs_descriptors[cond_descriptor])) + 1] * num_combs),
                             obs_descriptors[cond_descriptor]))
                else:
                    raise ValueError("cond_descriptor must be a list or np.ndarray of strings or numbers.")
            for desc in other_descriptors:  # fill out remaining obs_descriptors
                if isinstance(obs_descriptors[desc], list):
                    obs_descriptors[desc] = other_obs_combs[desc] + obs_descriptors[desc]
                elif isinstance(obs_descriptors[desc], np.ndarray):
                    # for these descriptors the values were taken from the existing ones,
                    # so they should be of the same type
                    obs_descriptors[desc] = np.concatenate(
                        (np.array(other_obs_combs[desc]), obs_descriptors[desc]))

        if all_c_scale is not None:  # tune the value of c, insert as last pattern
            all_ones = np.ones((1, self.n_channel))
            noise_sqrt = sqrtm(noise)
            measurements_whitened = measurements @ noise_sqrt
            all_ones_whitened = all_ones @ noise_sqrt
            mean_norm = np.mean(np.linalg.norm(measurements_whitened, axis=1))
            c_val = mean_norm * all_c_scale / np.linalg.norm(all_ones_whitened)
            all_c_measurements = c_val * np.ones((num_combs, self.n_channel))
            measurements_list.append(all_c_measurements)
            if isinstance(obs_descriptors[cond_descriptor], list):
                obs_descriptors[cond_descriptor].extend(['all_c'] * num_combs)
            elif isinstance(obs_descriptors[cond_descriptor], np.ndarray):
                if obs_descriptors[cond_descriptor].dtype.kind in ['U', 'S']:
                    obs_descriptors[cond_descriptor] = np.concatenate(
                        (obs_descriptors[cond_descriptor], np.array(['all_c'] * num_combs)))
                elif obs_descriptors[cond_descriptor].dtype.kind in ['i', 'f']:
                    if np.all(obs_descriptors[cond_descriptor]) >= 0:
                        obs_descriptors[cond_descriptor] = np.concatenate(
                            (obs_descriptors[cond_descriptor], np.array([-2] * num_combs)))
                    else:
                        obs_descriptors[cond_descriptor] = np.concatenate(
                            (obs_descriptors[cond_descriptor],
                             np.array([np.max(np.abs(obs_descriptors[cond_descriptor])) + 1] * num_combs)))
                else:
                    raise ValueError("cond_descriptor must be a list or np.ndarray of strings or numbers.")
            for desc in other_descriptors:  # fill out remaining obs_descriptors
                if isinstance(obs_descriptors[desc], list):
                    obs_descriptors[desc].extend(other_obs_combs[desc])
                elif isinstance(obs_descriptors[desc], np.ndarray):
                    obs_descriptors[desc] = np.concatenate(
                        (obs_descriptors[desc], np.array(other_obs_combs[desc])))

        self.measurements = np.vstack(measurements_list)
        if descriptors is None:
            descriptors = {}
        descriptors['noise'] = noise
        descriptors['is_framed'] = True
        descriptors['cond_descriptor'] = cond_descriptor
        descriptors['all_c_scale'] = all_c_scale
        descriptors['include_all_zeros'] = include_all_zeros
        descriptors['include_all_c'] = all_c_scale is not None
        descriptors['n_framing_patterns'] = int(include_all_zeros) + int(all_c_scale is not None)
        self.descriptors = parse_input_descriptor(descriptors)
        self.obs_descriptors = parse_input_descriptor(obs_descriptors)
        self.channel_descriptors = parse_input_descriptor(channel_descriptors)

    def get_sigmak(self, from_data: bool = False,
                   cv_desc: Optional[str] = None) -> np.ndarray:
        """Returns the sigma_k matrix for this dataset.

        If from_data is False, this will be the identity matrix with the
        rows/columns corresponding to the all-zero and all-c patterns set to
        zero. If set to True, sigma_k will be estimated from the data, and a
        cv_descriptor must be provided.

        Args:
            from_data (bool, optional): whether to estimate sigma_k from the
                data. Default is False.
            cv_desc (str, optional): crossvalidation descriptor, required if
                from_data is True. Default is None.

        Returns:
            np.ndarray: (n_cond x n_cond) sigma_k matrix.

        Raises:
            ValueError: when from_data is True and no cv_desc is given.
        """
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
                                               self.descriptors['noise'])
        return sigma_k

    def get_framed_rdm_mask(self) -> np.ndarray:
        """Returns a binary mask marking the RDM entries involving framing patterns.

        The mask is 1 for all RDM entries involving the all-zeros or all-c,
        and 0 otherwise, with RDM entries defined by cond_descriptor. This is
        useful when using whitened RDM comparators in case we wish to only use
        the distances involving the framed patterns when computing V.

        Returns:
            np.ndarray: (n_cond x n_cond) binary mask.
        """
        framed_inds, n_cond = self._get_framed_inds()
        mask = np.zeros((n_cond, n_cond))
        mask[framed_inds, :] = mask[:, framed_inds] = 1
        return mask

    def _get_framed_inds(self) -> Tuple[List[int], int]:
        """Returns the indices of the framing patterns and the number of conditions.

        Returns:
            tuple: (framed_inds, n_cond)
                framed_inds (List[int]): indices of the framing patterns.
                n_cond (int): number of conditions.
        """
        framed_inds = []
        cond_descriptor = self.descriptors['cond_descriptor']
        if (
            isinstance(self.obs_descriptors[cond_descriptor], list) or
            (isinstance(self.obs_descriptors[cond_descriptor], np.ndarray) and
            self.obs_descriptors[cond_descriptor].dtype.kind in ['U', 'S'])
        ):
            cond_order = list(get_unique_unsorted(self.obs_descriptors[cond_descriptor]))
            if 'all_z' in cond_order:
                framed_inds.append(cond_order.index('all_z'))
            if 'all_c' in cond_order:
                framed_inds.append(cond_order.index('all_c'))
        elif isinstance(self.obs_descriptors[cond_descriptor], np.ndarray) and self.obs_descriptors[cond_descriptor].dtype.kind in ['i', 'f']:
            cond_order = list(get_unique_unsorted(self.obs_descriptors[cond_descriptor]))
            if np.any(np.array(cond_order) == -1):
                framed_inds.append(cond_order.index(-1))
            if np.any(np.array(cond_order) == -2):
                framed_inds.append(cond_order.index(-2))
        return framed_inds, len(cond_order)
