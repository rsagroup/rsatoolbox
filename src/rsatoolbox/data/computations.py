#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset computations.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from rsatoolbox.util.data_utils import get_unique_inverse

if TYPE_CHECKING:
    from rsatoolbox.data.dataset import Dataset


def average_dataset(dataset: Dataset) -> np.ndarray:
    """Computes the average of a dataset.

    Args:
        dataset (Dataset): The dataset to operate on.

    Returns:
        np.ndarray: The average activation vector.
    """
    return np.mean(dataset.measurements, axis=0)


def average_dataset_by(dataset: Dataset, by: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the average of a dataset per value of a descriptor.

    Args:
        dataset (Dataset): The dataset to operate on.
        by (str): Which obs_descriptor to split by.

    Returns:
        tuple: (average, unique_values, n_obs)
            average (np.ndarray): The average activation vector.
            unique_values (np.ndarray): The unique descriptor values.
            n_obs (np.ndarray): The number of observations per unique value.
    """
    unique_values, inverse = get_unique_inverse(dataset.obs_descriptors[by])
    average = np.nan * np.empty(
        (len(unique_values), dataset.measurements.shape[1]))
    n_obs = np.nan * np.empty(len(unique_values))
    for i_v, _ in enumerate(unique_values):
        measurements = dataset.measurements[inverse == i_v, :]
        average[i_v] = np.mean(measurements, axis=0)
        n_obs[i_v] = measurements.shape[0]
    return average, unique_values, n_obs
