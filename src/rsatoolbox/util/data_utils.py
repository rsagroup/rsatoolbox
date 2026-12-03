#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collection of helper methods for data module

@author: baihan
"""

from __future__ import annotations
from collections.abc import Iterable
from typing import Union
import numpy as np


def extract_dict(dictionary: dict, indices: Union[int, Iterable]) -> dict:
    """Extract key-value pairs from a dictionary using the given indexes.

    Args:
        dictionary (dict): The dictionary to extract from.
        indices (Union[int, Iterable]): A single index or a collection of
            indexes selecting the entries of each value.

    Returns:
        dict: A copy of the dictionary with each value indexed by
            ``indices``.
    """
    extracted_dictionary = dictionary.copy()
    for k, v in dictionary.items():
        if isinstance(indices, Iterable):
            extracted_dictionary[k] = [v[idx] for idx in indices]
        else:
            extracted_dictionary[k] = v[indices]
    return extracted_dictionary


def get_unique_unsorted(array: np.ndarray) -> np.ndarray:
    """Return the unique values of an array, keeping their original order.

    Args:
        array (np.ndarray): The input array.

    Returns:
        np.ndarray: The unique values in the order of their first appearance.
    """
    u, indices = np.unique(array, return_index=True)
    temp = indices.argsort()
    return u[temp]


def get_unique_inverse(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the unique values in original order and the inverse index.

    The inverse index maps every entry of ``array`` back to the position of its
    value in the returned list of unique values.

    Args:
        array (np.ndarray): The input array.

    Returns:
        tuple: (u, inverse)

            u (np.ndarray): The unique values in the order of first appearance.
            inverse (np.ndarray): Index into ``u`` for each entry of ``array``.
    """
    u, indices, inverse = np.unique(array, return_index=True, return_inverse=True)
    # sort indices to remove sorting of np.unique
    temp = indices.argsort()
    # invert sorting permutation
    s = np.empty(temp.size, temp.dtype)
    s[temp] = np.arange(temp.size)
    return u[temp], s[inverse]
