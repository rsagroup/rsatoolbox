#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""helper methods to create RDMs at the end of calculations"""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from copy import deepcopy
from dataclasses import asdict
import numpy as np
from rsatoolbox.rdm.rdms import RDMs
from rsatoolbox.rdm.rkms import RKMs
from rsatoolbox.data import average_dataset_by

if TYPE_CHECKING:
    from rsatoolbox.data.base import DatasetBase
    from numpy.typing import NDArray
    from rsatoolbox.rdm.measures import DissimilarityMeasure
    from rsatoolbox.rdm.measures import KernelMeasure


def _build_rdms(
            utv: NDArray,
            ds: DatasetBase,
            measure: DissimilarityMeasure,
            obs_desc_name: str | None,
            obs_desc_vals: Optional[NDArray] = None,
            cv: Optional[str] = None,
            noise: Optional[NDArray] = None,
            label: Optional[str] = None,
        ) -> RDMs:
    """RDMs object for one RDM, given as its upper-triangular vector utv

    The RDMs are labelled with measure.label, or with label if given, and get
    the parameters of the measure as descriptors.
    """
    rdms = RDMs(
        dissimilarities=np.array([utv]),
        dissimilarity_measure=measure.label if label is None else label,
        rdm_descriptors=deepcopy(ds.descriptors)
    )
    if (obs_desc_vals is None) and (obs_desc_name is not None):
        # obtain the unique values in the target obs descriptor
        _, obs_desc_vals, _ = average_dataset_by(ds, obs_desc_name)

    if _averaging_occurred(ds, obs_desc_name, obs_desc_vals):
        orig_obs_desc_vals = np.asarray(ds.obs_descriptors[obs_desc_name])
        for dname, dvals in ds.obs_descriptors.items():
            dvals = np.asarray(dvals)
            avg_dvals = np.empty_like(obs_desc_vals, dtype=dvals.dtype)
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
    rdms.descriptors.update(asdict(measure))
    return rdms



def _build_rkms(
            kernel: NDArray,
            ds: DatasetBase,
            measure: KernelMeasure,
            obs_desc_name: str | None,
            obs_desc_vals: NDArray | None = None,
        ) -> RKMs:
    """RKMs object for one kernel matrix, given as an n_cond x n_cond matrix

    The RKMs are labelled with measure.label and get the parameters of the
    measure as descriptors. The pattern descriptors are made as in _build_rdms.
    """
    rkms = RKMs(
        values=np.array([kernel]),
        kernel_measure=measure.label,
        rkm_descriptors=deepcopy(ds.descriptors)
    )
    if (obs_desc_vals is None) and (obs_desc_name is not None):
        # obtain the unique values in the target obs descriptor
        _, obs_desc_vals, _ = average_dataset_by(ds, obs_desc_name)

    if _averaging_occurred(ds, obs_desc_name, obs_desc_vals):
        orig_obs_desc_vals = np.asarray(ds.obs_descriptors[obs_desc_name])
        for dname, dvals in ds.obs_descriptors.items():
            dvals = np.asarray(dvals)
            avg_dvals = np.empty_like(obs_desc_vals, dtype=dvals.dtype)
            for i, v in enumerate(obs_desc_vals):
                subset = dvals[orig_obs_desc_vals == v]
                if len(set(subset)) > 1:
                    break
                avg_dvals[i] = subset[0]
            else:
                rkms.pattern_descriptors[dname] = avg_dvals
    else:
        rkms.pattern_descriptors = deepcopy(ds.obs_descriptors)
    rkms.descriptors.update(asdict(measure))
    return rkms

def _averaging_occurred(
            ds: DatasetBase,
            obs_desc_name: str | None,
            obs_desc_vals: NDArray | None
        ) -> bool:
    if obs_desc_name is None:
        return False
    orig_obs_desc_vals = ds.obs_descriptors[obs_desc_name]
    return len(obs_desc_vals) != len(orig_obs_desc_vals)
