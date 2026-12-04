#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculation of noise ceilings.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, List, Tuple
import numpy as np
from rsatoolbox.util.inference_util import pool_rdm
from rsatoolbox.rdm import compare
from .crossvalsets import sets_leave_one_out_rdm

if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


def cv_noise_ceiling(rdms: RDMs, ceil_set: List[Tuple[RDMs, np.ndarray]],
                     test_set: List[Tuple[RDMs, np.ndarray]],
                     method: str = 'cosine',
                     pattern_descriptor: str = 'index') -> tuple[float, float]:
    """Calculate the noise ceiling for crossvalidation.

    The upper bound is calculated by pooling all RDMs for the appropriate
    patterns in the testsets. The lower bound is calculated by using only the
    appropriate RDMs from ceil_set for training.

    Args:
        rdms (RDMs): Complete data.
        ceil_set (List[Tuple[RDMs, np.ndarray]]): A list of the training RDMs
            with 2-tuple entries: (RDMs, pattern_idx).
        test_set (List[Tuple[RDMs, np.ndarray]]): A list of the test RDMs with
            2-tuple entries: (RDMs, pattern_idx).
        method (str, optional): Comparison method to use. Default is 'cosine'.
        pattern_descriptor (str, optional): Descriptor to group patterns.
            Default is 'index'.

    Returns:
        tuple: (noise_min, noise_max)
            noise_min (float): The lower noise ceiling bound.
            noise_max (float): The upper noise ceiling bound.
    """
    assert len(ceil_set) == len(test_set), \
        'train_set and test_set must have the same length'
    noise_min = []
    noise_max = []
    for i in range(len(ceil_set)):
        train = ceil_set[i]
        test = test_set[i]
        pred_train = pool_rdm(train[0], method=method)
        pred_train = pred_train.subsample_pattern(by=pattern_descriptor,
                                                  value=test[1])
        pred_test = pool_rdm(rdms, method=method)
        pred_test = pred_test.subsample_pattern(by=pattern_descriptor,
                                                value=test[1])
        noise_min.append(np.mean(compare(pred_train, test[0], method)))
        noise_max.append(np.mean(compare(pred_test, test[0], method)))
    noise_min = np.mean(np.array(noise_min))
    noise_max = np.mean(np.array(noise_max))
    return noise_min, noise_max


def boot_noise_ceiling(rdms: RDMs, method: str = 'cosine',
                       rdm_descriptor: str = 'index') -> tuple[float, float]:
    """Calculate a noise ceiling by leave one out and the full set.

    Args:
        rdms (RDMs): Data to calculate the noise ceiling.
        method (str, optional): Comparison method to use. Default is 'cosine'.
        rdm_descriptor (str, optional): Descriptor to group RDMs. Default is
            'index'.

    Returns:
        tuple: (noise_min, noise_max)
            noise_min (float): The lower noise ceiling bound.
            noise_max (float): The upper noise ceiling bound.
    """
    _, test_set, ceil_set = sets_leave_one_out_rdm(rdms, rdm_descriptor)
    pred_test = pool_rdm(rdms, method=method)
    noise_min = []
    noise_max = []
    for i in range(len(ceil_set)):
        train = ceil_set[i]
        test = test_set[i]
        pred_train = pool_rdm(train[0], method=method)
        noise_min.append(np.mean(compare(pred_train, test[0], method)))
        noise_max.append(np.mean(compare(pred_test, test[0], method)))
    noise_min = np.mean(np.array(noise_min))
    noise_max = np.mean(np.array(noise_max))
    return noise_min, noise_max
