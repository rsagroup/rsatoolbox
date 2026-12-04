#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generation of crossvalidation splits."""

from __future__ import annotations
from typing import TYPE_CHECKING, List, Optional, Tuple
from copy import deepcopy
import numpy as np
from rsatoolbox.util.rdm_utils import add_pattern_index
from rsatoolbox.util.inference_util import default_k_pattern, default_k_rdm
if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


def sets_leave_one_out_pattern(
        rdms: RDMs, pattern_descriptor: Optional[str]
        ) -> Tuple[List, List, List]:
    """Generates training and test sets by leaving one pattern group out.

    One level of pattern_descriptor is left out as a test set.
    This is only sensible if pattern_descriptor already defines larger groups!

    The ceil_set contains the rdms for the test-patterns from the
    training-rdms. This is required for computing the noise-ceiling.

    Args:
        rdms (RDMs): rdms to use.
        pattern_descriptor (Optional[str]): descriptor to select groups.
            If None, the pattern index is used.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): list of tuples (rdms, pattern_idx).
    """
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    train_set = []
    test_set = []
    ceil_set = []
    for i_pattern in pattern_select:
        pattern_idx_train = np.setdiff1d(pattern_select, i_pattern)
        rdms_train = rdms.subset_pattern(pattern_descriptor,
                                         pattern_idx_train)
        pattern_idx_test = [i_pattern]
        rdms_test = rdms.subset_pattern(pattern_descriptor,
                                        pattern_idx_test)
        rdms_ceil = rdms.subset_pattern(pattern_descriptor,
                                        pattern_idx_test)
        train_set.append((rdms_train, pattern_idx_train))
        test_set.append((rdms_test, pattern_idx_test))
        ceil_set.append((rdms_ceil, pattern_idx_test))
    return train_set, test_set, ceil_set


def sets_leave_one_out_rdm(
        rdms: RDMs, rdm_descriptor: str = 'index'
        ) -> Tuple[List, List, List]:
    """Generates training and test sets by leaving one RDM group out.

    One level of rdm_descriptor is left out as a test set.

    Args:
        rdms (RDMs): rdms to use.
        rdm_descriptor (str, optional): descriptor to select groups.
            Default is 'index'.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): list of tuples (rdms, pattern_idx).
    """
    rdm_select = rdms.rdm_descriptors[rdm_descriptor]
    rdm_select = np.unique(rdm_select)
    if len(rdm_select) > 1:
        train_set = []
        test_set = []
        for i_pattern in rdm_select:
            rdm_idx_train = np.setdiff1d(rdm_select, i_pattern)
            rdms_train = rdms.subset(rdm_descriptor,
                                     rdm_idx_train)
            rdm_idx_test = [i_pattern]
            rdms_test = rdms.subset(rdm_descriptor,
                                    rdm_idx_test)
            train_set.append((rdms_train, np.arange(rdms.n_cond)))
            test_set.append((rdms_test, np.arange(rdms.n_cond)))
        ceil_set = train_set
    else:
        Warning('leave one out called with only one group')
        train_set = [(rdms, np.arange(rdms.n_cond))]
        test_set = [(rdms, np.arange(rdms.n_cond))]
        ceil_set = [(rdms, np.arange(rdms.n_cond))]
    return train_set, test_set, ceil_set


def sets_k_fold(rdms: RDMs, k_rdm: Optional[int] = None,
                k_pattern: Optional[int] = None, random: bool = True,
                pattern_descriptor: Optional[str] = 'index',
                rdm_descriptor: str = 'index'
                ) -> Tuple[List, List, List]:
    """Generates training and test sets by splitting into k similar sized groups.

    This version splits both over rdms and over patterns
    resulting in k_rdm * k_pattern (training, test) pairs.

    If a k is set to 1 the corresponding dimension is not crossvalidated.

    Args:
        rdms (RDMs): rdms to use.
        k_rdm (int, optional): number of rdm groups. Default is None, which
            chooses a default based on the number of rdms.
        k_pattern (int, optional): number of pattern groups. Default is
            None, which chooses a default based on the number of patterns.
        random (bool, optional): whether the assignment shall be randomized.
            Default is True.
        pattern_descriptor (str, optional): descriptor to select pattern
            groups. Default is 'index'.
        rdm_descriptor (str, optional): descriptor to select rdm groups.
            Default is 'index'.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): list of tuples (rdms, pattern_idx).
    """
    rdm_select = rdms.rdm_descriptors[rdm_descriptor]
    rdm_select = np.unique(rdm_select)
    if k_rdm is None:
        k_rdm = default_k_rdm(len(rdm_select))
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    if k_pattern is None:
        k_pattern = default_k_pattern(len(pattern_select))
    assert k_rdm <= len(rdm_select), \
        'Can make at most as many groups as rdms'
    if random:
        np.random.shuffle(rdm_select)
    group_size_rdm = np.floor(len(rdm_select) / k_rdm)
    additional_rdms = len(rdm_select) % k_rdm
    train_set = []
    test_set = []
    ceil_set = []
    for i_group in range(k_rdm):
        test_idx = np.arange(i_group * group_size_rdm,
                             (i_group + 1) * group_size_rdm)
        if i_group < additional_rdms:
            test_idx = np.concatenate((test_idx, [len(rdm_select)-(i_group+1)]))
        if k_rdm <= 1:
            train_idx = test_idx
        else:
            train_idx = np.setdiff1d(np.arange(len(rdm_select)),
                                     test_idx)
        rdm_idx_test = [rdm_select[int(idx)] for idx in test_idx]
        rdm_idx_train = [rdm_select[int(idx)] for idx in train_idx]
        rdms_test = rdms.subsample(rdm_descriptor,
                                   rdm_idx_test)
        rdms_train = rdms.subsample(rdm_descriptor,
                                    rdm_idx_train)
        train_new, test_new, _ = sets_k_fold_pattern(
            rdms_train, k=k_pattern,
            pattern_descriptor=pattern_descriptor, random=random)
        ceil_new = deepcopy(test_new)
        for i_pattern in range(k_pattern):
            test_new[i_pattern][0] = rdms_test.subset_pattern(
                by=pattern_descriptor,
                value=test_new[i_pattern][1])
        train_set += train_new
        test_set += test_new
        ceil_set += ceil_new
    return train_set, test_set, ceil_set


def sets_k_fold_rdm(rdms: RDMs, k_rdm: Optional[int] = None,
                    random: bool = True, rdm_descriptor: str = 'index'
                    ) -> Tuple[List, List, List]:
    """Generates training and test sets by splitting the RDMs into k groups.

    The RDMs are split into k_rdm similar sized groups. All patterns are
    used in each set.

    Args:
        rdms (RDMs): rdms to use.
        k_rdm (int, optional): number of rdm groups. Default is None, which
            chooses a default based on the number of rdms.
        random (bool, optional): whether the assignment shall be randomized.
            Default is True.
        rdm_descriptor (str, optional): descriptor to select rdm groups.
            Default is 'index'.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): identical to train_set.
    """
    rdm_select = rdms.rdm_descriptors[rdm_descriptor]
    rdm_select = np.unique(rdm_select)
    if k_rdm is None:
        k_rdm = default_k_rdm(len(rdm_select))
    assert k_rdm <= len(rdm_select), \
        'Can make at most as many groups as rdms'
    if random:
        np.random.shuffle(rdm_select)
    group_size_rdm = np.floor(len(rdm_select) / k_rdm)
    additional_rdms = len(rdm_select) % k_rdm
    train_set = []
    test_set = []
    for i_group in range(k_rdm):
        test_idx = np.arange(i_group * group_size_rdm,
                             (i_group + 1) * group_size_rdm)
        if i_group < additional_rdms:
            test_idx = np.concatenate((test_idx, [len(rdm_select)-(i_group+1)]))
        train_idx = np.setdiff1d(np.arange(len(rdm_select)),
                                 test_idx)
        rdm_idx_test = [rdm_select[int(idx)] for idx in test_idx]
        rdm_idx_train = [rdm_select[int(idx)] for idx in train_idx]
        rdms_test = rdms.subsample(rdm_descriptor,
                                   rdm_idx_test)
        rdms_train = rdms.subsample(rdm_descriptor,
                                    rdm_idx_train)
        train_set.append([rdms_train, np.arange(rdms_train.n_cond)])
        test_set.append([rdms_test, np.arange(rdms_train.n_cond)])
    ceil_set = train_set
    return train_set, test_set, ceil_set


def sets_k_fold_pattern(rdms: RDMs, pattern_descriptor: Optional[str] = 'index',
                        k: Optional[int] = None, random: bool = False
                        ) -> Tuple[List, List, None]:
    """Generates training and test sets by splitting the patterns into k groups.

    This version splits in the given order or randomizes the order.
    For k=1 training and test_set are whole dataset, i.e. no crossvalidation
    is performed.

    For only crossvalidating over patterns there is no independent training
    set for calculating a noise ceiling for the patterns.
    To express this we set ceil_set to None, which makes the crossvalidation
    function calculate a leave one rdm out noise ceiling for the right
    patterns instead.

    Args:
        rdms (RDMs): rdms to use.
        pattern_descriptor (str, optional): descriptor to select groups.
            Default is 'index'.
        k (int, optional): number of groups. Default is None, which chooses
            a default based on the number of patterns.
        random (bool, optional): whether the assignment shall be randomized.
            Default is False.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (None): always None.
    """
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    if k is None:
        k = default_k_pattern(len(pattern_select))
    assert k <= len(pattern_select), \
        'Can make at most as many groups as conditions'
    if random:
        np.random.shuffle(pattern_select)
    group_size = np.floor(len(pattern_select) / k)
    additional_patterns = len(pattern_select) % k
    train_set = []
    test_set = []
    for i_group in range(k):
        test_idx = np.arange(i_group * group_size,
                             (i_group + 1) * group_size)
        if i_group < additional_patterns:
            test_idx = np.concatenate((test_idx, [len(pattern_select)-(i_group+1)]))
        if k <= 1:
            train_idx = test_idx
        else:
            train_idx = np.setdiff1d(np.arange(len(pattern_select)),
                                     test_idx)
        pattern_idx_test = [pattern_select[int(idx)] for idx in test_idx]
        pattern_idx_train = [pattern_select[int(idx)] for idx in train_idx]
        rdms_test = rdms.subset_pattern(pattern_descriptor,
                                        pattern_idx_test)
        rdms_train = rdms.subset_pattern(pattern_descriptor,
                                         pattern_idx_train)
        test_set.append([rdms_test, pattern_idx_test])
        train_set.append([rdms_train, pattern_idx_train])
    ceil_set = None
    return train_set, test_set, ceil_set


def sets_of_k_rdm(rdms: RDMs, rdm_descriptor: str = 'index', k: int = 5,
                  random: bool = False) -> Tuple[List, List, List]:
    """Generates training and test sets by splitting the RDMs into groups of k.

    This version splits in the given order or randomizes the order.
    If the number of rdms is not divisible by k, rdms are added to the
    first groups such that those have k+1 rdms.

    Args:
        rdms (RDMs): rdms to use.
        rdm_descriptor (str, optional): descriptor to select groups.
            Default is 'index'.
        k (int, optional): number of rdms per group. Default is 5.
        random (bool, optional): whether the assignment shall be randomized.
            Default is False.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): list of tuples (rdms, pattern_idx).
    """
    rdm_select = rdms.rdm_descriptors[rdm_descriptor]
    rdm_select = np.unique(rdm_select)
    assert k <= len(rdm_select) / 2, \
        'to form groups we can use at most half the patterns per group'
    n_groups = int(len(rdm_select) / k)
    return sets_k_fold_rdm(rdms, rdm_descriptor=rdm_descriptor,
                           k=n_groups, random=random)


def sets_of_k_pattern(rdms: RDMs, pattern_descriptor: Optional[str] = None,
                      k: int = 5, random: bool = False
                      ) -> Tuple[List, List, None]:
    """Generates training and test sets by splitting the patterns into groups of k.

    This version splits in the given order or randomizes the order.
    If the number of patterns is not divisible by k, patterns are added to
    the first groups such that those have k+1 patterns.

    Args:
        rdms (RDMs): rdms to use.
        pattern_descriptor (str, optional): descriptor to select groups.
            Default is None, which uses the pattern index.
        k (int, optional): number of patterns per group. Default is 5.
        random (bool, optional): whether the assignment shall be randomized.
            Default is False.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (None): always None.
    """
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    assert k <= len(pattern_select) / 2, \
        'to form groups we can use at most half the patterns per group'
    n_groups = int(len(pattern_select) / k)
    return sets_k_fold_pattern(rdms, pattern_descriptor=pattern_descriptor,
                               k=n_groups, random=random)


def sets_random(rdms: RDMs, n_rdm: Optional[int] = None,
                n_pattern: Optional[int] = None, n_cv: int = 2,
                pattern_descriptor: Optional[str] = 'index',
                rdm_descriptor: str = 'index') -> Tuple[List, List, List]:
    """Generates training and test sets by selecting random test sets.

    Random test sets of n_rdm RDMs and n_pattern patterns are selected and
    the rest of the data is used as the training set.

    If an n is set to 0 the corresponding dimension is not crossvalidated.

    Args:
        rdms (RDMs): rdms to split.
        n_rdm (int, optional): number of rdms per test set. Default is None,
            which chooses a default based on the number of rdms.
        n_pattern (int, optional): number of patterns per test set. Default
            is None, which chooses a default based on the number of patterns.
        n_cv (int, optional): number of crossvalidation folds to generate.
            Default is 2.
        pattern_descriptor (str, optional): descriptor to select pattern
            groups. Default is 'index'.
        rdm_descriptor (str, optional): descriptor to select rdm groups.
            Default is 'index'.

    Returns:
        tuple: (train_set, test_set, ceil_set)
            train_set (List): list of tuples (rdms, pattern_idx).
            test_set (List): list of tuples (rdms, pattern_idx).
            ceil_set (List): list of tuples (rdms, pattern_idx).
    """
    rdm_select = rdms.rdm_descriptors[rdm_descriptor]
    rdm_select = np.unique(rdm_select)
    if n_rdm is None:
        k_rdm = default_k_rdm(len(rdm_select))
        n_rdm = int(np.floor(len(rdm_select) / k_rdm))
    pattern_descriptor, pattern_select = \
        add_pattern_index(rdms, pattern_descriptor)
    if n_pattern is None:
        k_pattern = default_k_pattern(len(pattern_select))
        n_pattern = int(np.floor(len(pattern_select) / k_pattern))
    train_set = []
    test_set = []
    ceil_set = []
    for _i_group in range(n_cv):
        # shuffle
        np.random.shuffle(rdm_select)
        np.random.shuffle(pattern_select)
        # choose indices based on n_rdm
        if n_rdm == 0:
            train_idx = np.arange(len(rdm_select))
            test_idx = np.arange(len(rdm_select))
        else:
            test_idx = np.arange(n_rdm)
            train_idx = np.arange(n_rdm, len(rdm_select))
        # take subset of rdms
        rdm_idx_test = [rdm_select[int(idx)] for idx in test_idx]
        rdm_idx_train = [rdm_select[int(idx)] for idx in train_idx]
        rdms_test = rdms.subsample(rdm_descriptor,
                                   rdm_idx_test)
        rdms_train = rdms.subsample(rdm_descriptor,
                                    rdm_idx_train)
        # choose indices based on n_pattern
        if n_pattern == 0:
            train_idx = np.arange(len(pattern_select))
            test_idx = np.arange(len(pattern_select))
        else:
            test_idx = np.arange(n_pattern)
            train_idx = np.arange(n_pattern, len(pattern_select))
        pattern_idx_test = [pattern_select[int(idx)] for idx in test_idx]
        pattern_idx_train = [pattern_select[int(idx)] for idx in train_idx]
        rdms_test = rdms_test.subset_pattern(pattern_descriptor,
                                             pattern_idx_test)
        rdms_ceil = rdms_train.subset_pattern(pattern_descriptor,
                                              pattern_idx_test)
        rdms_train = rdms_train.subset_pattern(pattern_descriptor,
                                               pattern_idx_train)
        test_set.append([rdms_test, pattern_idx_test])
        train_set.append([rdms_train, pattern_idx_train])
        ceil_set.append([rdms_ceil, pattern_idx_test])
    return train_set, test_set, ceil_set
