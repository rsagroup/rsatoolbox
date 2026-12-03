#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descriptor handling.
Note: descriptor is assumed to be a list, to accommodate objects that don't fit well into strings,
such as arrays of varying sizes.
Some of these methods may convert numpy-array descriptors to list-types.

@author: adkipnis
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Dict, List, Optional, Union
from collections.abc import Iterable
import numpy as np
if TYPE_CHECKING:
    DescriptorDict = Dict[str, Union[List, np.ndarray]]


def bool_index(descriptor: Union[List, np.ndarray],
               value: Union[float, int, List]) -> np.ndarray:
    """Create a boolean index vector where a descriptor has a value.

    Args:
        descriptor (Union[List, np.ndarray]): Descriptor vector.
        value (Union[float, int, List]): Value or list of values to mark.

    Returns:
        np.ndarray: Boolean index vector where ``descriptor == value``.
    """
    descriptor = np.array(descriptor)
    if isinstance(value, (list, tuple, np.ndarray)):
        index = np.array([descriptor == v for v in value])
        index = np.any(index, axis=0)
    else:
        index = np.array(descriptor == value)
    return index


def num_index(descriptor: Union[List, np.ndarray],
              value: Union[float, int, List]) -> np.ndarray:
    """Create an integer index vector where a descriptor has a value.

    Args:
        descriptor (Union[List, np.ndarray]): Descriptor vector.
        value (Union[float, int, List]): Value or list of values to mark.

    Returns:
        np.ndarray: Index vector of the positions where ``descriptor == value``.
    """
    return np.where(bool_index(descriptor, value))[0]


def format_descriptor(descriptors: dict) -> str:
    """Format a descriptor dictionary as a string.

    Args:
        descriptors (dict): The descriptor dictionary.

    Returns:
        str: A formatted string showing the dictionary.
    """
    string_descriptors = ''
    for entry in descriptors:
        string_descriptors = (string_descriptors +
                              f'{entry} = {descriptors[entry]}\n'
                              )
    return string_descriptors


def parse_input_descriptor(descriptors: Optional[dict]) -> dict:
    """Parse an input descriptor, ensuring it is a dictionary.

    If the input is ``None`` it is replaced by an empty dict. Otherwise an
    error is raised.

    Args:
        descriptors (Optional[dict]): The descriptor dictionary.

    Returns:
        dict: The descriptor dictionary.

    Raises:
        ValueError: If ``descriptors`` is not a dictionary.
    """
    if descriptors is None:
        descriptors = {}
    elif not isinstance(descriptors, dict):
        raise ValueError('Descriptors must be dictionaries!')
    return descriptors


def check_descriptor_length(descriptor: dict, n_element: int) -> bool:
    """Check whether the entries of a descriptor dictionary have the right length.

    Single strings are converted to a list of one element.

    Args:
        descriptor (dict): The descriptor dictionary.
        n_element (int): The correct length of the descriptors.

    Returns:
        bool: True if all entries have the right length, else False.
    """
    for k, v in descriptor.items():
        if isinstance(v, str):
            v = [v]
        if isinstance(v, Iterable) and len(v) != n_element:
            return False
    return True


def subset_descriptor(descriptor: dict,
                      indices: Union[int, Iterable]) -> dict:
    """Retrieve a subset of a descriptor given by indices.

    Args:
        descriptor (dict): The descriptor dictionary.
        indices (Union[int, Iterable]): The indices to be extracted.

    Returns:
        dict: The selected subset of the descriptor.
    """
    extracted_descriptor = {}
    if isinstance(indices, Iterable):
        for k, v in descriptor.items():
            extracted_descriptor[k] = [v[index] for index in indices]
    else:
        for k, v in descriptor.items():
            extracted_descriptor[k] = [v[indices]]
    return extracted_descriptor


def append_descriptor(descriptor: dict, desc_new: dict) -> dict:
    """Append a descriptor to an existing one.

    Args:
        descriptor (dict): The descriptor dictionary, with list-like values.
        desc_new (dict): The descriptor dictionary to append.

    Returns:
        dict: The longer descriptor.
    """
    for k, v in descriptor.items():
        assert k in desc_new.keys(), f'appended descriptors misses key {k}'
        descriptor[k] = list(v) + list(desc_new[k])
    descriptor['index'] = list(range(len(descriptor['index'])))
    return descriptor


def check_descriptor_length_error(descriptor: Optional[dict],
                                 name: str,
                                 n_element: int) -> None:
    """Raise an error if the given descriptor does not have the right length.

    Args:
        descriptor (Optional[dict]): The descriptor dictionary.
        name (str): Descriptor name used for the error message.
        n_element (int): The desired descriptor length.

    Raises:
        AttributeError: If ``descriptor`` has mismatched dimensions.
    """
    if descriptor is not None:
        if not check_descriptor_length(descriptor, n_element):
            raise AttributeError(
                name + " have mismatched dimension with measurements.")


def dict_to_list(d_dict: dict) -> dict:
    """Convert a dictionary read from an hdf5 file to a list-based dictionary.

    Args:
        d_dict (dict): The dictionary to convert.

    Returns:
        dict: The dictionary with its values converted to lists.
    """
    for k, v in d_dict.items():
        if isinstance(v, dict):
            d_dict[k] = [
                d_dict[k][str(i)]
                for i in range(len(d_dict[k]))]
        else:
            d_dict[k] = list(d_dict[k])
    return d_dict


def desc_eq(a: DescriptorDict, b: DescriptorDict) -> bool:
    """Check whether two descriptor-style dictionaries are equal.

    Args:
        a (DescriptorDict): Dictionary with list or array values.
        b (DescriptorDict): Dictionary with list or array values.

    Returns:
        bool: True if the two dictionaries have the same keys and values.
    """
    if set(a.keys()) == set(b.keys()):
        return all(
            all(np.asarray(a[k]) == np.asarray(b[k])) for k in a.keys()
        )
    return False
