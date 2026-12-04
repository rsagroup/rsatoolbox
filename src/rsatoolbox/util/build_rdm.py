#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper methods to create RDMs at the end of calculations."""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from copy import deepcopy
import numpy as np
from rsatoolbox.rdm.rdms import RDMs
from rsatoolbox.data import average_dataset_by

if TYPE_CHECKING:
    from rsatoolbox.data.base import DatasetBase
    from numpy.typing import NDArray


def _build_rdms(
            utv: NDArray,
            ds: DatasetBase,
            method: str,
            obs_desc_name: Optional[str],
            obs_desc_vals: Optional[NDArray] = None,
            cv: Optional[str] = None,
            noise: Optional[NDArray] = None
        ) -> RDMs:
    """Builds RDMs for a given dataset and method.

    Args:
        utv (np.ndarray): The upper triangular vector of dissimilarities.
        ds (DatasetBase): The dataset the RDM was computed from.
        method (str): The dissimilarity measure used.
        obs_desc_name (Optional[str]): The name of the observation descriptor
            used for averaging.
        obs_desc_vals (np.ndarray, optional): The values of the observation
            descriptor. Default is None, in which case they are computed.
        cv (str, optional): The name of the cross-validation descriptor.
            Default is None.
        noise (np.ndarray, optional): The noise precision matrix.
            Default is None.

    Returns:
        RDMs: The built RDMs.
    """
    rdms = RDMs(
        dissimilarities=np.array([utv]),
        dissimilarity_measure=method,
        rdm_descriptors=deepcopy(ds.descriptors)
    )
    if (obs_desc_vals is None) and (obs_desc_name is not None):
        # obtain the unique values in the target obs descriptor
        _, obs_desc_vals, _ = average_dataset_by(ds, obs_desc_name)

    if _averaging_occurred(ds, obs_desc_name, obs_desc_vals):
        orig_obs_desc_vals = np.asarray(ds.obs_descriptors[obs_desc_name])
        for dname, dvals in ds.obs_descriptors.items():
            dvals = np.asarray(dvals)
            avg_dvals = np.full_like(obs_desc_vals, np.nan, dtype=dvals.dtype)
            for i, v in enumerate(obs_desc_vals):
                subset = dvals[orig_obs_desc_vals == v]
                if len(set(subset)) > 1:
                    break
                avg_dvals[i] = subset[0]
            else:
                rdms.pattern_descriptors[dname] = avg_dvals
    else:
        rdms.pattern_descriptors = deepcopy(ds.obs_descriptors)
    # Additional rdm_descriptors
    if noise is not None:
        rdms.descriptors['noise'] = noise
    if cv is not None:
        rdms.descriptors['cv_descriptor'] = cv
        rdms.descriptors['n_fold'] = len(np.unique(ds.obs_descriptors[cv]))
    return rdms


def _averaging_occurred(
            ds: DatasetBase,
            obs_desc_name: Optional[str],
            obs_desc_vals: Optional[NDArray]
        ) -> bool:
    """Checks if averaging occurred for the given observation descriptor.

    Args:
        ds (DatasetBase): The dataset.
        obs_desc_name (Optional[str]): The name of the observation descriptor.
        obs_desc_vals (Optional[np.ndarray]): The values of the observation
            descriptor.

    Returns:
        bool: True if averaging occurred, False otherwise.
    """
    if obs_desc_name is None:
        return False
    orig_obs_desc_vals = ds.obs_descriptors[obs_desc_name]
    return len(obs_desc_vals) != len(orig_obs_desc_vals)
