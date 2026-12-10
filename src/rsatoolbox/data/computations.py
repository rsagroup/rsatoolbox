#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset computations
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from rsatoolbox.util.data_utils import get_unique_inverse
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from rsatoolbox.data.base import DatasetBase


def average_dataset(dataset: DatasetBase) -> NDArray:
    """
    computes the average of a dataset

    Args:
        dataset(rsatoolbox.data.Dataset): the dataset to operate on

    Returns:
        numpy.ndarray: average: average activation vector
    """
    return np.mean(dataset.measurements, axis=0)


def average_dataset_by(dataset: DatasetBase, by: str) -> tuple[NDArray, NDArray, NDArray]:

    """
    computes the average of a dataset per value of a descriptor

    Args:
        dataset(rsatoolbox.data.Dataset): the dataset to operate on
        by(String): which obs_descriptor to split by

    Returns:
        numpy.ndarray: average: average activation vector
    """
    unique_values, inverse = get_unique_inverse(dataset.obs_descriptors[by])
    average = np.full((len(unique_values), dataset.measurements.shape[1]), np.nan)
    n_obs = np.full(len(unique_values), np.nan)
    for i_v, _ in enumerate(unique_values):
        measurements = dataset.measurements[inverse == i_v, :]
        average[i_v] = np.mean(measurements, axis=0)
        n_obs[i_v] = measurements.shape[0]
    return average, unique_values, n_obs
