#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inference module: bootstrapping
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from rsatoolbox.util.rdm_utils import add_pattern_index

if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


def bootstrap_sample(rdms: RDMs, rdm_descriptor: str = 'index', pattern_descriptor: str = 'index') -> tuple[RDMs, np.ndarray, np.ndarray]:
    """Draw a bootstrap sample from the data.

    This function generates a bootstrap sample of RDMs resampled over
    measurements and patterns. By default every pattern and RDM sample is
    treated independently. If desired descriptor names can be passed in
    descriptors and in pattern_descriptors to group rdms instead.

    Args:
        rdms (RDMs): Data to be used.
        rdm_descriptor (str, optional): Descriptor to group the samples by. For
            each unique value of the descriptor each sample will either contain
            all RDMs with this value or none. Default: 'index'.
        pattern_descriptor (str, optional): Descriptor to group the patterns by.
            Each group of patterns will be in or out of the sample as a whole.
            Default: 'index'.

    Returns:
        tuple: (rdms, rdm_idx, pattern_idx)
            rdms (RDMs): Subsampled dataset with equal number of groups in both
                patterns and measurements of the rdms.
            rdm_idx (np.ndarray): Sampled rdm indices.
            pattern_idx (np.ndarray): Sampled pattern descriptor indices.
    """
    rdm_select = np.unique(rdms.rdm_descriptors[rdm_descriptor])
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    rdm_idx = np.random.randint(0, len(rdm_select),
                                size=len(rdm_select))
    rdm_idx = rdm_select[rdm_idx]
    rdms = rdms.subsample(rdm_descriptor, rdm_idx)
    pattern_idx = np.random.randint(0, len(pattern_select),
                                    size=len(pattern_select))
    pattern_idx = pattern_select[pattern_idx]
    rdms = rdms.subsample_pattern(pattern_descriptor,
                                  pattern_idx)
    return rdms, rdm_idx, pattern_idx


def bootstrap_sample_rdm(rdms: RDMs, rdm_descriptor: str = 'index') -> tuple[RDMs, np.ndarray]:
    """Draw a bootstrap sample of the data.

    This function generates a bootstrap sample of RDMs resampled over
    measurements. By default every RDM sample is treated independently.
    If desired a descriptor name can be passed in rdm_descriptor to group rdms.

    Args:
        rdms (RDMs): Data to be used.
        rdm_descriptor (str, optional): Descriptor to group the samples by. For
            each unique value of the descriptor each sample will either contain
            all RDMs with this value or none. Default: 'index'.

    Returns:
        tuple: (rdms, rdm_idx)
            rdms (RDMs): Subsampled dataset with equal number of groups of rdms.
            rdm_idx (np.ndarray): Sampled rdm indices.
    """
    rdm_select = np.unique(rdms.rdm_descriptors[rdm_descriptor])
    rdm_sample = np.random.randint(0, len(rdm_select),
                                   size=len(rdm_select))
    rdm_idx = rdm_select[rdm_sample]
    rdms = rdms.subsample(rdm_descriptor, rdm_idx)
    return rdms, rdm_idx


def bootstrap_sample_pattern(rdms: RDMs, pattern_descriptor: str = 'index') -> tuple[RDMs, np.ndarray]:
    """Draw a bootstrap sample of the data.

    This function generates a bootstrap sample of RDMs resampled over
    patterns. By default every pattern is treated independently. If desired
    a descriptor name can be passed in pattern_descriptor to group patterns.

    Args:
        rdms (RDMs): Data to be used.
        pattern_descriptor (str, optional): Descriptor to group the patterns by.
            Each group of patterns will be in or out of the sample as a whole.
            Default: 'index'.

    Returns:
        tuple: (rdms, pattern_idx)
            rdms (RDMs): Subsampled dataset with equal number of pattern groups.
            pattern_idx (np.ndarray): Sampled pattern descriptor index values for
                subsampling other rdms.
    """
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    pattern_idx = np.random.randint(0, len(pattern_select),
                                    size=len(pattern_select))
    pattern_idx = pattern_select[pattern_idx]
    rdms = rdms.subsample_pattern(pattern_descriptor,
                                  pattern_idx)
    return rdms, pattern_idx
