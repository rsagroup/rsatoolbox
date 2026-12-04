#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bootstrap-testset evaluation methods.

Variants of taking a bootstrap sample and taking the unsampled patterns as
a test set.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Callable
import numpy as np
from rsatoolbox.util.inference_util import input_check_model
from .bootstrap import bootstrap_sample
from .bootstrap import bootstrap_sample_rdm
from .bootstrap import bootstrap_sample_pattern
from .evaluate import crossval

if TYPE_CHECKING:
    from rsatoolbox.model.model import Model
    from rsatoolbox.rdm.rdms import RDMs


def bootstrap_testset(models: Model, data: RDMs, method: str = 'cosine',
                      fitter: Optional[Callable] = None, N: int = 1000,
                      pattern_descriptor: Optional[str] = None,
                      rdm_descriptor: Optional[str] = None) -> tuple[
                          np.ndarray, np.ndarray, np.ndarray]:
    """Take a bootstrap sample and evaluate on the unsampled RDMs and patterns.

    Also returns the size of each test_set to allow later weighting or
    selection if this is desired.

    Args:
        models (Model): Models to be evaluated.
        data (RDMs): RDM data to use.
        method (str, optional): Comparison method to use. Default is 'cosine'.
        fitter (Optional[Callable], optional): Fitting function. Default is None.
        pattern_descriptor (Optional[str], optional): Descriptor to group
            patterns. Default is None.
        rdm_descriptor (Optional[str], optional): Descriptor to group RDMs.
            Default is None.

    Returns:
        tuple: (evaluations, n_rdm, n_pattern)
            evaluations (np.ndarray): Vector of evaluations of length N.
            n_rdm (np.ndarray): Number of RDMs for each test_set.
            n_pattern (np.ndarray): Number of patterns for each test_set.
    """
    models, evaluations, _, fitter = input_check_model(models, None, fitter, N)
    n_rdm = np.zeros(N, dtype=int)
    n_pattern = np.zeros(N, dtype=int)
    if pattern_descriptor is None:
        data.pattern_descriptors['index'] = np.arange(data.n_cond)
        pattern_descriptor = 'index'
    if rdm_descriptor is None:
        data.rdm_descriptors['index'] = np.arange(data.n_rdm)
        rdm_descriptor = 'index'
    for i_sample in range(N):
        sample, rdm_idx, pattern_idx = bootstrap_sample(
            data,
            rdm_descriptor=rdm_descriptor,
            pattern_descriptor=pattern_descriptor)
        train_set = [[sample, pattern_idx]]
        rdm_idx_test = data.rdm_descriptors[rdm_descriptor]
        rdm_idx_test = np.setdiff1d(rdm_idx_test, rdm_idx)
        pattern_idx_test = data.pattern_descriptors[pattern_descriptor]
        pattern_idx_test = np.setdiff1d(pattern_idx_test, pattern_idx)
        if len(pattern_idx_test) >= 3 and len(rdm_idx_test) >= 1:
            rdms_test = data.subsample_pattern(pattern_descriptor,
                                               pattern_idx_test)
            rdms_test = rdms_test.subsample(rdm_descriptor, rdm_idx_test)
            test_set = [[rdms_test, pattern_idx_test]]
            evaluations[i_sample] = crossval(
                models, data, train_set, test_set,
                method=method, fitter=fitter,
                pattern_descriptor=pattern_descriptor).evaluations[:, 0]
        else:
            evaluations[i_sample] = np.nan
        n_rdm[i_sample] = len(rdm_idx_test)
        n_pattern[i_sample] = len(pattern_idx_test)
    return evaluations, n_rdm, n_pattern


def bootstrap_testset_pattern(models: Model, data: RDMs, method: str = 'cosine',
                              fitter: Optional[Callable] = None, N: int = 1000,
                              pattern_descriptor: Optional[str] = None) -> tuple[
                                  np.ndarray, np.ndarray]:
    """Take a bootstrap sample and evaluate on the unsampled patterns.

    Also returns the size of each test_set to allow later weighting or
    selection if this is desired.

    Args:
        models (Model): Model to be evaluated.
        data (RDMs): RDM data to use.
        method (str, optional): Comparison method to use. Default is 'cosine'.
        fitter (Optional[Callable], optional): Fitting function for the model.
            Default is None.
        pattern_descriptor (Optional[str], optional): Descriptor to group
            patterns. Default is None.

    Returns:
        tuple: (evaluations, n_pattern)
            evaluations (np.ndarray): Vector of evaluations.
            n_pattern (np.ndarray): Number of patterns for each test_set.
    """
    models, evaluations, _, fitter = input_check_model(models, None, fitter, N)
    n_pattern = np.zeros(N, dtype=int)
    if pattern_descriptor is None:
        data.pattern_descriptors['index'] = np.arange(data.n_cond)
        pattern_descriptor = 'index'
    for i_sample in range(N):
        sample, pattern_idx = bootstrap_sample_pattern(
            data, pattern_descriptor=pattern_descriptor)
        train_set = [[sample, pattern_idx]]
        pattern_idx_test = data.pattern_descriptors[pattern_descriptor]
        pattern_idx_test = np.setdiff1d(pattern_idx_test, pattern_idx)
        if len(pattern_idx_test) >= 3:
            rdms_test = data.subsample_pattern(pattern_descriptor,
                                               pattern_idx_test)
            test_set = [[rdms_test, pattern_idx_test]]
            evaluations[i_sample] = crossval(
                models, data, train_set, test_set,
                method=method, fitter=fitter,
                pattern_descriptor=pattern_descriptor).evaluations[:, 0]
        else:
            evaluations[i_sample] = np.nan
        n_pattern[i_sample] = len(pattern_idx_test)
    return evaluations, n_pattern


def bootstrap_testset_rdm(models: Model, data: RDMs, method: str = 'cosine',
                          fitter: Optional[Callable] = None, N: int = 1000,
                          rdm_descriptor: Optional[str] = None) -> tuple[
                              np.ndarray, np.ndarray]:
    """Take a bootstrap sample and evaluate on the unsampled RDMs.

    Also returns the size of each test_set to allow later weighting or
    selection if this is desired.

    Args:
        models (Model): Model to be evaluated.
        data (RDMs): RDM data to use.
        method (str, optional): Comparison method to use. Default is 'cosine'.
        fitter (Optional[Callable], optional): Fitting function for the model.
            Default is None.
        N (int, optional): Number of bootstrap samples. Default is 1000.
        rdm_descriptor (Optional[str], optional): Descriptor to group RDMs.
            Default is None.

    Returns:
        tuple: (evaluations, n_rdm)
            evaluations (np.ndarray): Vector of evaluations.
            n_rdm (np.ndarray): Number of RDMs for each test_set.
    """
    models, evaluations, _, fitter = input_check_model(models, None, fitter, N)
    n_rdm = np.zeros(N, dtype=int)
    if rdm_descriptor is None:
        data.rdm_descriptors['index'] = np.arange(data.n_rdm)
        rdm_descriptor = 'index'
    data.pattern_descriptors['index'] = np.arange(data.n_cond)
    pattern_descriptor = 'index'
    for i_sample in range(N):
        sample, rdm_idx = bootstrap_sample_rdm(
            data, rdm_descriptor=rdm_descriptor)
        pattern_idx = np.arange(data.n_cond)
        train_set = [[sample, pattern_idx]]
        rdm_idx_test = data.rdm_descriptors[rdm_descriptor]
        rdm_idx_test = np.setdiff1d(rdm_idx_test, rdm_idx)
        if len(rdm_idx_test) >= 1:
            rdms_test = data.subsample(rdm_descriptor, rdm_idx_test)
            test_set = [[rdms_test, pattern_idx]]
            evaluations[i_sample] = crossval(
                models, data, train_set, test_set,
                method=method, fitter=fitter,
                pattern_descriptor=pattern_descriptor).evaluations[:, 0]
        else:
            evaluations[i_sample] = np.nan
        n_rdm[i_sample] = len(rdm_idx_test)
    return evaluations, n_rdm
