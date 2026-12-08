#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparison methods for comparing two RDMs objects
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Union
import warnings
import itertools as it
import numpy as np
import os
import pickle
import scipy.stats
from scipy import linalg
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats._stats import _kendall_dis
from scipy.spatial.distance import squareform
from statistics import mode
from rsatoolbox.util.matrix import pairwise_contrast_sparse
from rsatoolbox.util.matrix import pairwise_contrast
from rsatoolbox.util.rdm_utils import _get_n_from_reduced_vectors
from rsatoolbox.util.rdm_utils import _get_n_from_length
from rsatoolbox.util.matrix import row_col_indicator_g, row_col_indicator_g_sparse
from rsatoolbox.util.rdm_utils import batch_to_matrices
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from numpy import float64, ndarray
    from scipy.sparse import spmatrix
    from rsatoolbox.rdm.rdms import RDMs


def compare(
        rdm1: RDMs,
        rdm2: RDMs,
        method='cosine',
        v: Optional[Union[NDArray, sparse.spmatrix]] = None,
        sigma_k: Optional[NDArray] = None) -> NDArray:
    """Calculates the similarity between two RDMs objects using a chosen method

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs

        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs

        method (string): which method to use, options are:

            'cosine' = cosine similarity

            'spearman' = spearman rank correlation

            'corr' = pearson correlation

            'kendall' = kendall-tau b

            'tau-a' = kendall-tau a

            'rho-a' = spearman correlation without tie correction

            'corr_cov' = pearson correlation after whitening

            'cosine_cov' = unbiased distance correlation
            which is equivalent to the cosine dinstance after whitening

            'neg_riem_dist' = negative riemannian distance

            'bures' = bures similarity of equivalend cented kernel matrices

            'bures_metric' = distances based on bures similarity, which is a metric

        v (numpy.ndarray or scipy.sparse.spmatrix):
            Variance-covariance matrix of the dissimilarity estimates, calculated using get_v.
            Used only for methods 'corr_cov' and 'cosine_cov'.
            For RDMs of framed data (see Dataset.frame), these methods leave out
            the distance between the two frame patterns, which has no noise.

        sigma_k (numpy.ndarray):
            Noise covariance between the conditions, from which V is computed
            with get_v. Used only for methods 'corr_cov' and 'cosine_cov';
            pass either sigma_k or v, not both.

    Returns:
        numpy.ndarray: dist:
            pariwise similarities between the RDMs from the RDMs objects
    """
    if method == 'cosine':
        sim = compare_cosine(rdm1, rdm2)
    elif method == 'spearman':
        sim = compare_spearman(rdm1, rdm2)
    elif method == 'corr':
        sim = compare_correlation(rdm1, rdm2)
    elif method in ('kendall', 'tau-b'):
        sim = compare_kendall_tau(rdm1, rdm2)
    elif method == 'tau-a':
        sim = compare_kendall_tau_a(rdm1, rdm2)
    elif method == 'rho-a':
        sim = compare_rho_a(rdm1, rdm2)
    elif method == 'corr_cov':
        if sigma_k is not None:
            if v is not None:
                raise ValueError('Pass either sigma_k or v, not both')
            v = get_v(rdm1.n_cond, sigma_k=sigma_k)
        sim = compare_correlation_cov_weighted(rdm1, rdm2, v=v)
    elif method == 'cosine_cov':
        if sigma_k is not None:
            if v is not None:
                raise ValueError('Pass either sigma_k or v, not both')
            v = get_v(rdm1.n_cond, sigma_k=sigma_k)
        sim = compare_cosine_cov_weighted(rdm1, rdm2, v=v)
    elif method == 'neg_riem_dist':
        sim = compare_neg_riemannian_distance(rdm1, rdm2, sigma_k=sigma_k)
    elif method == 'bures':
        sim = compare_bures_similarity(rdm1, rdm2)
    elif method == 'bures_metric':
        sim = compare_bures_metric(rdm1, rdm2)
    else:
        raise ValueError('Unknown RDM comparison method requested!')
    return sim


def compare_cosine(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """Calculates the cosine similarities between two RDMs objects

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist
            cosine similarity between the two RDMs

    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    sim = _cosine(vector1, vector2)
    return sim


def compare_correlation(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """Calculates the correlations between two RDMs objects

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            correlations between the two RDMs

    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    # compute by subtracting the mean and then calculating cosine similarity
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine(vector1, vector2)
    return sim


def compare_cosine_cov_weighted(
        rdm1: RDMs,
        rdm2: RDMs,
        v: Optional[Union[NDArray, sparse.spmatrix]] = None
        ) -> NDArray:
    """Calculates the cosine similarities between two RDMs objects after whitening
    with the covariance of the entries

    For RDMs of framed data (see Dataset.frame), the distance between the two
    frame patterns is left out, since it has no noise.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
        v (numpy.ndarray or scipy.sparse.spmatrix):
            Variance-covariance matrix of the dissimilarity estimates, calculated
            using get_v. Without it, the V of independent, equally noisy
            conditions is used.

    Returns:
        numpy.ndarray: dist:
            cosine similarities between the two RDMs

    """
    vector1, vector2, nan_idx = _parse_input_rdms(
        rdm1, rdm2, exclude=_frame_pair(rdm1) | _frame_pair(rdm2))
    sim = _cosine_cov_weighted(vector1, vector2, v, nan_idx)
    return sim


def compare_correlation_cov_weighted(
        rdm1: RDMs,
        rdm2: RDMs,
        v: Optional[Union[NDArray, sparse.spmatrix]] = None
        ) -> NDArray:
    """Calculates the correlations between two RDMs objects after whitening
    with the covariance of the entries

    For RDMs of framed data (see Dataset.frame), the distance between the two
    frame patterns is left out, since it has no noise.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
        v (numpy.ndarray or scipy.sparse.spmatrix):
            Variance-covariance matrix of the dissimilarity estimates, calculated
            using get_v. Without it, the V of independent, equally noisy
            conditions is used.

    Returns:
        numpy.ndarray: dist:
            correlations between the two RDMs

    """
    # sigma_k[frozen_inds, :] = 0
    # sigma_k[:, frozen_inds] = 0
    vector1, vector2, nan_idx = _parse_input_rdms(
        rdm1, rdm2, exclude=_frame_pair(rdm1) | _frame_pair(rdm2))
    # compute by subtracting the mean and then calculating cosine similarity
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine_cov_weighted(vector1, vector2, v, nan_idx)
    return sim


def compare_spearman(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """Calculates the spearman rank correlation coefficient between
    two RDMs objects (fast, but inadequate if any of the models predicts
    some tied dissimilarities)

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            rank correlations between the two RDMs

    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    vector1 = np.apply_along_axis(scipy.stats.rankdata, 1, vector1)
    vector2 = np.apply_along_axis(scipy.stats.rankdata, 1, vector2)
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine(vector1, vector2)
    return sim


def compare_rho_a(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """Calculates the spearman rank correlation coefficient under random tie
    breaking between two RDMs objects, specifically an analytical
    solution for the expected value thereof (fast and appropriate in general,
    even when some or all models predict some tied dissimilarities)

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            rank correlations between the two RDMs

    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    vector1 = np.apply_along_axis(scipy.stats.rankdata, 1, vector1)
    vector2 = np.apply_along_axis(scipy.stats.rankdata, 1, vector2)
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    n = vector1.shape[1]
    sim = np.einsum('ij,kj->ik', vector1, vector2) / (n ** 3 - n) * 12
    return sim


def compare_kendall_tau(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """Calculates the conventional Kendall rank correlation coefficient
    (i.e. Kendall-tau b) between two RDMs objects (slow and inadequate if any
    of the models predicts some tied dissimilarities). We here use the
    implementation from scipy.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            kendall-tau correlation between the two RDMs
    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    sim = _all_combinations(vector1, vector2, _kendall_tau)
    return sim


def compare_kendall_tau_a(rdm1: RDMs, rdm2: RDMs) -> NDArray[float64]:
    """Calculates the Kendall rank correlation coefficient without tie
    adjustment in the denominator (i.e. Kendall-tau a) between two RDMs objects
    (slow and appropriate in general, even when some or all models predict
    some tied dissimilarities). We here use the implementation from scipy.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            kendall-tau a between the two RDMs
    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    sim = _all_combinations(vector1, vector2, _tau_a)
    return sim


def compare_neg_riemannian_distance(
        rdm1: RDMs, rdm2: RDMs, sigma_k: Optional[NDArray] = None
        ) -> NDArray:
    """Calculates the negative Riemannian distance between two RDMs objects.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            negative Riemannian distance between the two RDMs
    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    n_cond = _get_n_from_length(vector1.shape[1])
    if sigma_k is None:
        sigma_k = np.eye(n_cond)
    P = np.block([-1 * np.ones((n_cond - 1, 1)), np.eye(n_cond - 1)])
    sigma_k_hat = P @ sigma_k @ P.T
    # construct RDM to 2nd-moment (G) transformation
    pairs = pairwise_contrast(np.arange(n_cond - 1))
    pairs[pairs == -1] = 1
    T = np.block([
        [np.eye(n_cond - 1), np.zeros((n_cond - 1, vector1.shape[1] - n_cond + 1))],
        [0.5 * pairs, np.diag(-0.5 * np.ones(vector1.shape[1] - n_cond + 1))]])
    vec_G1 = vector1 @ np.transpose(T)
    vec_G2 = vector2 @ np.transpose(T)

    sim = _all_combinations(vec_G1, vec_G2, _riemannian_distance, sigma_k_hat)
    return sim


def compare_bures_similarity(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """calculates the Bures similarity between two RDMs objects.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            Bures similarity between the two RDMs
    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    G1, _, _ = batch_to_matrices(-vector1 / 2)
    G2, _, _ = batch_to_matrices(-vector2 / 2)
    s1 = np.mean(G1, 1, keepdims=True)
    G1 = G1 - s1 - np.transpose(s1, (0, 2, 1)) + np.mean(s1, 2, keepdims=True)
    s2 = np.mean(G2, 1, keepdims=True)
    G2 = G2 - s2 - np.transpose(s2, (0, 2, 1)) + np.mean(s2, 2, keepdims=True)
    sim = _all_combinations(G1, G2, _bures_similarity_first_way)
    return sim


def compare_bures_metric(rdm1: RDMs, rdm2: RDMs) -> NDArray:
    """calculates the squared Bures metric between two RDMs objects.

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
    Returns:
        numpy.ndarray: dist:
            squared Bures metric between the two RDMs
    """
    vector1, vector2, _ = _parse_input_rdms(rdm1, rdm2)
    G1, _, _ = batch_to_matrices(-vector1 / 2)
    G2, _, _ = batch_to_matrices(-vector2 / 2)
    s1 = np.mean(G1, 1, keepdims=True)
    G1 = G1 - s1 - np.transpose(s1, (0, 2, 1)) + np.mean(s1, 2, keepdims=True)
    s2 = np.mean(G2, 1, keepdims=True)
    G2 = G2 - s2 - np.transpose(s2, (0, 2, 1)) + np.mean(s2, 2, keepdims=True)
    sim = _all_combinations(G1, G2, _sq_bures_metric_first_way)
    return sim


def _all_combinations(vectors1, vectors2, func, *args, **kwargs):
    """runs a function func on all combinations of v1 in vectors1
    and v2 in vectors2 and puts the results into an array

    Args:
        vectors1 (numpy.ndarray):
            first set of values
        vectors1 (numpy.ndarray):
            second set of values
        func (function):
            function to be applied, should take two input vectors
            and return one scalar
    Returns:
        numpy.ndarray: value: function result over all pairs

    """
    value = np.empty((len(vectors1), len(vectors2)))
    for k1, v1 in enumerate(vectors1):
        for k2, v2 in enumerate(vectors2):
            value[k1, k2] = func(v1, v2, *args, **kwargs)
    return value


def _cosine_cov_weighted_slow(vector1, vector2, v, nan_idx=None):
    """computes the cosine similarities between two sets of vectors
    after whitening by their covariance.

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector1 (numpy.ndarray):
            second vectors (2D)
        v (numpy.ndarray or scipy.sparse.spmatrix):
            variance-covariance matrix of the dissimilarity estimates, for the
            full RDM vectors (before NaN entries were removed), as computed
            by get_v. Required: this path is for a V supplied by the caller;
            without one, _cosine_cov_weighted uses the faster equivalent
            computation for the default V.
        nan_idx (numpy.ndarray):
            vector of non-nan entries from input parsing

    Returns:
        cos (float):
            cosine of the angle between vectors

    """
    if nan_idx is not None:
        v = v[nan_idx][:, nan_idx]
    # compute V^-1 vector1/2 for all vectors by solving Vx = vector1/2
    vector1_m = np.array([scipy.sparse.linalg.cg(v, vector1[i], atol=0)[0]
                          for i in range(vector1.shape[0])])
    vector2_m = np.array([scipy.sparse.linalg.cg(v, vector2[i], atol=0)[0]
                          for i in range(vector2.shape[0])])
    # compute the inner products v1^T (V^-1 v2) for all combinations
    cos = np.einsum('ij,kj->ik', vector1, vector2_m)
    # divide by sqrt(v1^T (V^-1 v1))
    cos /= np.sqrt(np.einsum('ij,ij->i', vector1,
                             vector1_m)).reshape((-1, 1))
    # divide by sqrt(v2^T (V^-1 v2))
    cos /= np.sqrt(np.einsum('ij,ij->i', vector2,
                             vector2_m)).reshape((1, -1))
    return cos


def _correct_covariance_for_frozen_patterns(v, n_cond, frozen_inds):
    '''Rules:
        1. If a shared pattern is frozen, set covariance to zero
        2. If one pattern in a pair is frozen, set variance to half.
        3. If both patterns frozen, set variance to zero.
    '''
    frozen_inds = set(frozen_inds)
    if len(frozen_inds) == 0:
        return v

    # Fetch cached value if it exists.
    fname = "_".join(str(num) for num in sorted(frozen_inds)) + f"_{n_cond}conds" + "_cov_matrix.pkl"
    if os.path.exists(fname):
        with open(fname, 'rb') as f:
            v = pickle.load(f)
        return v

    for (i, (x1, y1)), (j, (x2, y2)) in it.product(enumerate(it.combinations(range(n_cond), 2)),
                                                   enumerate(it.combinations(range(n_cond), 2))):
        if len(np.unique([x1, y1, x2, y2])) == 4:  # if no shared patterns, skip
            continue

        if len(np.unique([x1, y1, x2, y2])) == 2:  # if the same pair:
            num_frozen = np.sum([num in frozen_inds for num in [x1, y1]])
            if num_frozen == 2:
                v[i, j] = 0
            elif num_frozen == 1:
                v[i, j] /= 2

        if len(np.unique([x1, y1, x2, y2])) == 3:  # if one shared pattern
            # Check if the shared pattern is frozen, and if so, set the entry to zero.
            rep_ind = mode([x1, y1, x2, y2])
            if rep_ind in frozen_inds:
                v[i, j] = 0
    with open(fname, 'wb') as f:
        pickle.dump(v, f, pickle.HIGHEST_PROTOCOL)
    return v


def _cosine_cov_weighted(vector1, vector2, sigma_k=None, nan_idx=None):
    """computes the cosine angles between two sets of vectors
    weighted by the covariance
    If no covariance is given this is computed using the linear CKA,
    which is equivalent in this case and faster to compute.
    Otherwise reverts to _cosine_cov_weighted_slow.

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector1 (numpy.ndarray):
            second vectors (2D)
        v (numpy.ndarray or scipy.sparse.spmatrix):
            variance-covariance matrix between dissimilarity estimates

    Returns:
        cos (float):
            cosine angle between vectors

    """
    if v is not None:
        cos = _cosine_cov_weighted_slow(vector1, vector2, v=v, nan_idx=nan_idx)
    else:
        if nan_idx is None:
            nan_idx = np.ones(vector1[0].shape, bool)
        # Compute the extended version of RDM vectors in whitened space
        vector1_m = _cov_weighting(vector1, nan_idx)
        vector2_m = _cov_weighting(vector2, nan_idx)
        cos = _cosine(vector1_m, vector2_m)
    return cos


def _cov_weighting(vector, nan_idx, use_sparse=None):
    """Transforms an array of RDM vectors in to representation
    in which the elements are isotropic. This is a stretched-out
    second moment matrix, with the diagonal elements appended.
    To account for the fact that the off-diagonal elements are
    only there once, they are multipled by 2

    Args:
        vector (numpy.ndarray):
            RDM vectors (2D) N x n_dist

    Returns:
        vector_w:
            weighted vectors (M x n_dist + n_cond)

    """
    N, n_dist = vector.shape
    n_cond = _get_n_from_length(nan_idx.shape[0])
    vector_w = -0.5 * np.c_[vector, np.zeros((N, n_cond))]
    if use_sparse is None:
        SPARSE_THRESHOLD = 100  # threshold for switching to sparse matrices
        use_sparse = (n_cond >= SPARSE_THRESHOLD)
    if use_sparse and not np.all(nan_idx):
        # use sparse float indicator matrices
        rowI, colI = row_col_indicator_g_sparse(n_cond, dtype=np.float64)  # type: ignore
    elif use_sparse:
        rowI, colI = row_col_indicator_g(n_cond)  # use dense indicator matrices
    else:
        rowI, colI = row_col_indicator_g(n_cond)  # use dense indicator matrices
    sumI = rowI + colI
    if np.all(nan_idx):
        # column and row means
        m = vector_w @ sumI / n_cond
        # Overall mean
        mm = np.sum(vector_w * 2, axis=1, keepdims=True) / (n_cond * n_cond)
        # subtract the column and row means and add overall mean
        vector_w = vector_w - m @ sumI.T + mm
    else:
        nan_idx_ext = np.concatenate((nan_idx, np.ones(n_cond, bool)))
        sumI = sumI[np.where(nan_idx_ext)[0]]
        # get matrix for double centering with missing values:
        sumI[n_dist:, :] /= 2
        if use_sparse:
            diag = scipy.sparse.diags(
                np.concatenate((np.ones(n_dist) / 2, np.ones(n_cond))))
            # one line version much faster here!
            vector_w = vector_w - (
                vector_w
                @ sumI
                @ scipy.sparse.linalg.inv(sumI.T @ (diag @ sumI))
                @ (diag @ sumI).T)
        else:
            diag = np.concatenate((np.ones((n_dist, 1)) / 2, np.ones((n_cond, 1))))
            # one line version much faster here!
            vector_w = vector_w - (
                vector_w
                @ sumI @ np.linalg.inv(sumI.T @ (diag * sumI)) @ (diag * sumI).T)
    # Weight the off-diagnoal terms double
    vector_w[:, :n_dist] = vector_w[:, :n_dist] * np.sqrt(2)
    return vector_w


def _cosine(vector1, vector2):
    """computes the cosine angles between two sets of vectors

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector1 (numpy.ndarray):
            second vectors (2D)
    Returns:
        cos (float):
            cosine angle between vectors

    """
    norm_1 = np.sqrt(np.einsum('ij,ij->i', vector1, vector1))
    norm_2 = np.sqrt(np.einsum('ij,ij->i', vector2, vector2))
    sel_1 = norm_1 > 0
    sel_2 = norm_2 > 0
    # without more indexing if all vectors are nonzero length
    if np.all(sel_1) and np.all(sel_2):
        # compute all inner products
        cos_ok = np.einsum('ij,kj->ik', vector1, vector2)
        # divide by sqrt of the inner products with themselves
        cos_ok /= norm_1.reshape((-1, 1))
        cos_ok /= norm_2.reshape((1, -1))
        return cos_ok
    # keep track of indexing if some vectors are 0
    # compute all inner products
    cos_ok = np.einsum('ij,kj->ik', vector1[sel_1], vector2[sel_2])
    # divide by sqrt of the inner products with themselves
    cos_ok /= norm_1[sel_1].reshape((-1, 1))
    cos_ok /= norm_2[sel_2].reshape((1, -1))
    cos = np.zeros((vector1.shape[0], vector2.shape[0]))
    np.putmask(cos, np.outer(norm_1 > 0, norm_2 > 0), cos_ok)
    return cos


def _riemannian_distance(vec_G1, vec_G2, sigma_k):
    """computes the Riemannian distance between two vectorized second moments

    Args:
        vec_G1 (numpy.ndarray):
            first vectorized second-moment
        vec_G2 (numpy.ndarray):
            second vectorized second-moment

        Returns:
            neg_riem (float):
                negative riemannian distance
    """
    n_cond = _get_n_from_length(len(vec_G1))
    G1 = np.diag(vec_G1[0:(n_cond - 1)]) + squareform(vec_G1[(n_cond - 1):len(vec_G1)])
    G2 = np.diag(vec_G2[0:(n_cond - 1)]) + squareform(vec_G2[(n_cond - 1):len(vec_G2)])

    def fun(theta):
        return np.sqrt((np.log(linalg.eigvalsh(
            np.exp(theta[0]) * G1 + np.exp(theta[1]) * sigma_k, G2)) ** 2).sum())

    theta = minimize(fun, (0, 0), method='Nelder-Mead')
    neg_riem = -1 * theta.fun
    return neg_riem


def _kendall_tau(vector1, vector2):
    """computes the kendall-tau between two vectors

    Args:
        vector1 (numpy.ndarray):
            first vector
        vector1 (numpy.ndarray):
            second vector
    Returns:
        tau (float):
            kendall-tau

    """
    tau = scipy.stats.kendalltau(vector1, vector2).correlation
    return tau


def _tau_a(vector1, vector2):
    """computes kendall-tau a between two vectors
    based on modifying scipy.stats.kendalltau

    Args:
        vector1 (numpy.ndarray):
            first vector
        vector1 (numpy.ndarray):
            second vector
    Returns:
        tau (float):
            kendall-tau a

    """
    size = vector1.size
    vector1, vector2 = _sort_and_rank(vector1, vector2)
    vector2, vector1 = _sort_and_rank(vector2, vector1)
    dis = _kendall_dis(vector1, vector2)  # discordant pairs
    obs = np.r_[True, (vector1[1:] != vector1[:-1]) |
                      (vector2[1:] != vector2[:-1]), True]
    cnt = np.diff(np.nonzero(obs)[0]).astype('int64', copy=False)
    ntie = (cnt * (cnt - 1) // 2).sum()  # joint ties
    xtie, _, _ = _count_rank_tie(vector1)  # ties in x, stats
    ytie, _, _ = _count_rank_tie(vector2)  # ties in y, stats
    tot = (size * (size - 1)) // 2
    # Note that tot = con + dis + (xtie - ntie) + (ytie - ntie) + ntie
    #               = con + dis + xtie + ytie - ntie
    con_minus_dis = tot - xtie - ytie + ntie - 2 * dis
    tau = con_minus_dis / tot
    # Limit range to fix computational errors
    tau = min(1., max(-1., tau))
    return tau


def _sort_and_rank(vector1, vector2):
    """does the sort and rank step of the _tau calculation"""
    perm = np.argsort(vector2, kind='mergesort')
    vector1 = vector1[perm]
    vector2 = vector2[perm]
    vector2 = np.r_[True, vector2[1:] != vector2[:-1]].cumsum(dtype=np.intp)
    return vector1, vector2


def _count_rank_tie(ranks):
    """ counts tied ranks for kendall-tau calculation"""
    cnt = np.bincount(ranks).astype('int64', copy=False)
    cnt = cnt[cnt > 1]
    return ((cnt * (cnt - 1) // 2).sum(),
            (cnt * (cnt - 1.) * (cnt - 2)).sum(),
            (cnt * (cnt - 1.) * (2 * cnt + 5)).sum())


def get_v(
        n_cond: Optional[int] = None,
        sigma_k: Optional[ndarray] = None,
        rdm: Optional[RDMs] = None,
        rdm_mask: Optional[ndarray] = None,
) -> spmatrix:
    """Estimates V, the variance-covariance matrix of the dissimilarity estimates.

    Args:
        n_cond(int): number of experimental conditions defining the RDM entries.
            Optional when rdm is given: then it is taken from the RDM.
        sigma_k(np.array): covariance matrix between experimental conditions.
            Leave blank to default to identity matrix,
            or provide a 1-D vector to create diagonal matrix with specified diagonal.
        rdm: if given, incorporates the estimated distances between patterns into the V estimate.
            Must record n_fold, the number of independent measurements per condition,
            in rdm.descriptors (crossvalidated RDMs such as crossnobis do).
            If it holds several RDMs, only the first is used.
        rdm_mask(np.array): n_cond x n_cond symmetric mask of the distances of
            rdm to use in V: 1 to use a distance, 0 to ignore it (treat it as
            zero). E.g. rdm.get_framing_mask() for framed RDMs. Requires rdm.

    Returns:
        v(sparse matrix): the estimated variance-covariance matrix of the dissimilarity estimates

    Raises:
        ValueError: if any of these holds:

            - neither n_cond nor rdm is given
            - rdm does not record n_fold
            - rdm_mask is given without rdm
            - rdm_mask is not a symmetric n_cond x n_cond matrix of zeros and ones
    """
    if n_cond is None:
        if rdm is None:
            raise ValueError('Pass n_cond, or an RDMs object')
        n_cond = rdm.n_cond
    if rdm is not None:
        if 'n_fold' not in rdm.descriptors:
            raise ValueError(
                'If passing an RDMs object, it needs the descriptor n_fold: '
                'the number of independent measurements per condition')
        if rdm.n_rdm > 1:
            warnings.warn(
                f'You passed an RDMs object with {rdm.n_rdm} RDMs; get_v only uses the '
                'first one. Typically you want one V per data RDM: call get_v for each RDM '
                'separately (e.g. `get_v(rdm=rdms[i])`).')
    if rdm_mask is not None:
        if rdm is None:
            raise ValueError('rdm_mask selects distances of an RDM: pass the RDM too (rdm=)')
        rdm_mask = np.asarray(rdm_mask)
        if rdm_mask.shape != (n_cond, n_cond):
            raise ValueError(
                f'rdm_mask must be an n_cond x n_cond matrix ({n_cond} x {n_cond}), '
                f'not of shape {rdm_mask.shape}')
        if not np.isin(rdm_mask, [0, 1]).all():
            raise ValueError('rdm_mask must contain only zeros and ones')
        if not np.array_equal(rdm_mask, rdm_mask.T):
            raise ValueError('rdm_mask must be symmetric')

    # First compute signal-independent component of V
    # calculate Xi
    c_mat = pairwise_contrast_sparse(np.arange(n_cond))
    if sigma_k is None:
        xi = c_mat @ c_mat.transpose()
    elif sigma_k.ndim == 1:
        sigma_k = scipy.sparse.diags(sigma_k)
        xi = c_mat @ sigma_k @ c_mat.transpose()
    else:
        sigma_k = scipy.sparse.csr_matrix(sigma_k)
        xi = c_mat @ sigma_k @ c_mat.transpose()
    # if no RDM provided, return the signal-independent component
    if rdm is None:
        v = xi.multiply(xi).tocsc()
        return v

    # If RDM provided, compute full V
    n_fold = rdm.descriptors["n_fold"]
    if rdm.dissimilarity_measure == 'crossnobis':
        n_fold -= 1  # adjust for crossnobis bias correction
    D = rdm.get_matrices()[0]
    if rdm_mask is not None:  # apply mask if given
        D = D * (rdm_mask.astype(int))
    v_noise = xi.multiply(xi).tocsc() / n_fold
    v_signal = -xi.multiply(c_mat @ D @ c_mat.transpose()).tocsc()

    V = v_signal + v_noise
    return V


def _parse_input_rdms(rdm1, rdm2, exclude: Optional[ndarray] = None):
    """Gets the vector representation of input RDMs, raises an error if
    the two RDMs objects have different dimensions

    Args:
        rdm1 (rsatoolbox.rdm.RDMs):
            first set of RDMs
        rdm2 (rsatoolbox.rdm.RDMs):
            second set of RDMs
        exclude (numpy.ndarray):
            optional boolean vector of entries to leave out, like NaNs

    """
    if not isinstance(rdm1, np.ndarray):
        vector1 = rdm1.get_vectors()
    else:
        if len(rdm1.shape) == 1:
            vector1 = rdm1.reshape(1, -1)
        else:
            vector1 = rdm1
    if not isinstance(rdm2, np.ndarray):
        vector2 = rdm2.get_vectors()
    else:
        if len(rdm2.shape) == 1:
            vector2 = rdm2.reshape(1, -1)
        else:
            vector2 = rdm2
    if not vector1.shape[1] == vector2.shape[1]:
        raise ValueError('rdm1 and rdm2 must be RDMs of equal shape')
    # A NaN in any RDM means that position must be excluded from all
    nan_mask = ~np.isnan(vector1).any(axis=0)
    if not np.all(nan_mask == ~np.isnan(vector2).any(axis=0)):
        # Only raise error when rdm1 and rdm2 conflict
        raise ValueError('rdm1 and rdm2 have different nan positions')
    if exclude is not None:
        nan_mask = nan_mask & ~exclude
    vector1_no_nan = vector1[:, nan_mask].reshape(vector1.shape[0], -1)
    vector2_no_nan = vector2[:, nan_mask].reshape(vector2.shape[0], -1)
    return vector1_no_nan, vector2_no_nan, nan_mask


def _frame_pair(rdm: RDMs | ndarray) -> ndarray:
    """Marks the distance between the two frame patterns (all-zero and all-c)

    That distance has no noise, so the whitened comparisons leave it out. All
    False for arrays and for RDMs of data that were not framed (see
    Dataset.frame).
    """
    if isinstance(rdm, np.ndarray):
        return np.zeros(rdm.shape[-1], bool)
    if 'framing' not in rdm.pattern_descriptors:
        return np.zeros(rdm.dissimilarities.shape[1], bool)
    is_frame = np.asarray(rdm.pattern_descriptors['framing']) != 'original'
    pair = np.outer(is_frame, is_frame)
    np.fill_diagonal(pair, False)
    return squareform(pair, checks=False)


def _sq_bures_metric_first_way(A, B):
    va, ua = np.linalg.eigh(A)
    Asq = ua @ (np.sqrt(np.maximum(va[:, None], 0.0)) * ua.T)
    return (
        np.trace(A) + np.trace(B)
        - 2 * np.sum(np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(Asq @ B @ Asq))))
    )


def _sq_bures_metric_second_way(A, B):
    va, ua = np.linalg.eigh(A)
    vb, ub = np.linalg.eigh(B)
    sva = np.sqrt(np.maximum(va, 0.0))
    svb = np.sqrt(np.maximum(vb, 0.0))
    return (
        np.sum(va) + np.sum(vb) - 2 * np.sum(
            np.linalg.svd(
                (sva[:, None] * ua.T) @ (ub * svb[None, :]),
                compute_uv=False
            )
        )
    )


def _bures_similarity_first_way(A, B):
    va, ua = np.linalg.eigh(A)
    Asq = ua @ (np.sqrt(np.maximum(va[:, None], 0.0)) * ua.T)
    num = np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh(Asq @ B @ Asq), 0.0)))
    denom = np.sqrt(np.trace(A) * np.trace(B))
    return num / denom


def _bures_similarity_second_way(A, B):
    va, ua = np.linalg.eigh(A)
    vb, ub = np.linalg.eigh(B)
    sva = np.sqrt(np.maximum(va, 0.0))
    svb = np.sqrt(np.maximum(vb, 0.0))
    num = np.sum(
        np.linalg.svd(
            (sva[:, None] * ua.T) @ (ub * svb[None, :]),
            compute_uv=False
        )
    )
    denom = np.sqrt(np.sum(va) * np.sum(vb))
    return num / denom
