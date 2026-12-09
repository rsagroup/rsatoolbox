"""Profiles: one value per condition, calculated from a dataset

The mean profile holds the mean of each condition's pattern across channels,
the norm profile the length (L2 norm) of each pattern.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from rsatoolbox.data.computations import average_dataset_by
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from rsatoolbox.data.base import DatasetBase


def calc_mean_profile(dataset: DatasetBase, descriptor: str) -> tuple[NDArray, NDArray]:
    """Calculates the mean of each condition's pattern across channels

    Args:
        dataset (rsatoolbox.data.base.DatasetBase):
            The dataset the profile is calculated from
        descriptor (str):
            obs_descriptor that defines the conditions; observations with the
            same value are averaged. Required, unlike in calc_rdm: I could not
            think of a use for profiles of single observations, indexed by
            position; please open an issue if you have one.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: the profile, one value per
        condition, and the conditions' descriptor values, sorted like the
        patterns of calc_rdm
    """
    patterns, conditions = _condition_patterns(dataset, descriptor)
    return patterns.mean(axis=1), conditions


def calc_norm_profile(dataset: DatasetBase, descriptor: str) -> tuple[NDArray, NDArray]:
    """Calculates the length (L2 norm) of each condition's pattern

    The squared norms are the diagonal of the kernel matrix that calc_rkm
    gives for the same descriptor, without remove_mean.

    Args:
        dataset (rsatoolbox.data.base.DatasetBase):
            The dataset the profile is calculated from
        descriptor (str):
            obs_descriptor that defines the conditions; observations with the
            same value are averaged. Required, unlike in calc_rdm: I could not
            think of a use for profiles of single observations, indexed by
            position; please open an issue if you have one.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: the profile, one value per
        condition, and the conditions' descriptor values, sorted like the
        patterns of calc_rdm
    """
    patterns, conditions = _condition_patterns(dataset, descriptor)
    return np.linalg.norm(patterns, axis=1), conditions


def _condition_patterns(dataset: DatasetBase, descriptor: str) -> tuple[NDArray, NDArray]:
    """The average pattern of each condition, sorted by condition as in calc_rdm"""
    patterns, conditions, _ = average_dataset_by(dataset, descriptor)
    order = np.argsort(conditions, kind='stable')
    return patterns[order], conditions[order]
