"""Base class for Dataset."""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Union, IO
import numpy as np
from rsatoolbox.util.descriptor_utils import check_descriptor_length_error
from rsatoolbox.util.descriptor_utils import format_descriptor
from rsatoolbox.util.descriptor_utils import parse_input_descriptor
from rsatoolbox.io.hdf5 import write_dict_hdf5
from rsatoolbox.io.pkl import write_dict_pkl
from rsatoolbox.util.file_io import remove_file


class DatasetBase:
    """Abstract dataset class.

    Defines members that every class needs to have, but does not
    implement any interesting behavior. Inherit from this class
    to define specific dataset types.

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

    Attributes:
        measurements (np.ndarray): n_obs x n_channel 2d-array.
        n_obs (int): number of observations.
        n_channel (int): number of channels.
        descriptors (dict): descriptors (metadata).
        obs_descriptors (dict): observation descriptors.
        channel_descriptors (dict): channel descriptors.

    Raises:
        AttributeError: when measurements is not a 2d-array.
    """

    def __init__(self, measurements: np.ndarray,
                 descriptors: Optional[Dict] = None,
                 obs_descriptors: Optional[Dict] = None,
                 channel_descriptors: Optional[Dict] = None,
                 check_dims: bool = True) -> None:
        if measurements.ndim != 2:
            raise AttributeError(
                "measurements must be in dimension n_obs x n_channel")
        self.measurements = measurements
        self.n_obs, self.n_channel = self.measurements.shape
        if check_dims:
            check_descriptor_length_error(obs_descriptors,
                                          "obs_descriptors",
                                          self.n_obs
                                          )
            check_descriptor_length_error(channel_descriptors,
                                          "channel_descriptors",
                                          self.n_channel
                                          )
        self.descriptors = parse_input_descriptor(descriptors)
        self.obs_descriptors = parse_input_descriptor(obs_descriptors)
        self.channel_descriptors = parse_input_descriptor(channel_descriptors)

    def __repr__(self) -> str:
        """Defines the string which is printed for the object."""
        return (f'rsatoolbox.data.{self.__class__.__name__}(\n'
                f'measurements = \n{self.measurements}\n'
                f'descriptors = \n{self.descriptors}\n'
                f'obs_descriptors = \n{self.obs_descriptors}\n'
                f'channel_descriptors = \n{self.channel_descriptors}\n'
                )

    def __str__(self) -> str:
        """Defines the output of print."""
        string_desc = format_descriptor(self.descriptors)
        string_obs_desc = format_descriptor(self.obs_descriptors)
        string_channel_desc = format_descriptor(self.channel_descriptors)
        if self.measurements.shape[0] > 5:
            measurements = self.measurements[:5, :]
        else:
            measurements = self.measurements
        return (f'rsatoolbox.data.{self.__class__.__name__}\n'
                f'measurements = \n{measurements}\n...\n\n'
                f'descriptors: \n{string_desc}\n\n'
                f'obs_descriptors: \n{string_obs_desc}\n\n'
                f'channel_descriptors: \n{string_channel_desc}\n'
                )

    def __eq__(self, other: object) -> bool:
        """Equality check, to be implemented in the specific Dataset class.

        Args:
            other (DatasetBase): The object to compare to.

        Returns:
            bool: False if other is not a DatasetBase, never returns otherwise.

        Raises:
            NotImplementedError: This is not valid if not implemented
                by the specific Dataset class.
        """
        if isinstance(other, DatasetBase):
            raise NotImplementedError()
        else:
            return False

    def copy(self) -> DatasetBase:
        """Copy Dataset, to be implemented in child class.

        Returns:
            DatasetBase: Never returns.

        Raises:
            NotImplementedError: raised if not implemented.
        """
        raise NotImplementedError

    def split_obs(self, by: str) -> List[DatasetBase]:
        """Returns a list of Datasets split by obs.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[DatasetBase]: list of Datasets, split by the selected
            obs_descriptor.

        Raises:
            NotImplementedError: raised if not implemented.
        """
        raise NotImplementedError(
            "split_obs function not implemented in used Dataset class!")

    def split_channel(self, by: str) -> List[DatasetBase]:
        """Returns a list of Datasets split by channels.

        Args:
            by (str): the descriptor by which the splitting is made.

        Returns:
            List[DatasetBase]: list of Datasets, split by the selected
            channel_descriptor.

        Raises:
            NotImplementedError: raised if not implemented.
        """
        raise NotImplementedError(
            "split_channel function not implemented in used Dataset class!")

    def subset_obs(self, by: str, value: Any) -> DatasetBase:
        """Returns a subsetted Dataset defined by certain obs value.

        Args:
            by (str): the descriptor by which the subset selection is made
                from obs dimension.
            value (Any): the value by which the subset selection is made
                from obs dimension.

        Returns:
            DatasetBase: Dataset with subset defined by the selected
            obs_descriptor.

        Raises:
            NotImplementedError: raised if not implemented.
        """
        raise NotImplementedError(
            "subset_obs function not implemented in used Dataset class!")

    def subset_channel(self, by: str, value: Any) -> DatasetBase:
        """Returns a subsetted Dataset defined by certain channel value.

        Args:
            by (str): the descriptor by which the subset selection is made
                from channel dimension.
            value (Any): the value by which the subset selection is made
                from channel dimension.

        Returns:
            DatasetBase: Dataset with subset defined by the selected
            channel_descriptor.

        Raises:
            NotImplementedError: raised if not implemented.
        """
        raise NotImplementedError(
            "subset_channel function not implemented in used Dataset class!")

    def save(self, filename: Union[str, IO], file_type: str = 'hdf5',
             overwrite: bool = False) -> None:
        """Saves the dataset object to a file.

        Args:
            filename (Union[str, IO]): path to the file [or opened file].
            file_type (str, optional): Type of file to create:
                'hdf5' (hdf5 file) or 'pkl' (pickle file). Default is 'hdf5'.
            overwrite (bool, optional): overwrites file if it already exists.
                Default is False.
        """
        data_dict = self.to_dict()
        if overwrite:
            remove_file(filename)
        if file_type == 'hdf5':
            write_dict_hdf5(filename, data_dict)
        elif file_type == 'pkl':
            write_dict_pkl(filename, data_dict)

    def to_dict(self) -> Dict:
        """Generates a dictionary to recreate the dataset object.

        Used for saving to disc.

        Returns:
            Dict: dictionary with dataset information.
        """
        data_dict = {}
        data_dict['measurements'] = self.measurements
        data_dict['descriptors'] = self.descriptors
        data_dict['obs_descriptors'] = self.obs_descriptors
        data_dict['channel_descriptors'] = self.channel_descriptors
        data_dict['type'] = type(self).__name__
        return data_dict
