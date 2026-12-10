#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparison methods for comparing two RDMs objects
"""
from __future__ import annotations
from typing import TYPE_CHECKING
import warnings
import numpy as np
import scipy.stats
from scipy import linalg
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats._stats import _kendall_dis
from scipy.spatial.distance import squareform
from rsatoolbox.util.matrix import pairwise_contrast_sparse
from rsatoolbox.util.matrix import pairwise_contrast
from rsatoolbox.util.rdm_utils import _get_n_from_length
from rsatoolbox.util.matrix import row_col_indicator_g, row_col_indicator_g_sparse
from rsatoolbox.util.rdm_utils import batch_to_matrices
if TYPE_CHECKING:
    from collections.abc import Callable
    from numpy.typing import NDArray
    from numpy import float64
    from scipy.sparse import spmatrix
    from rsatoolbox.rdm.rdms import RDMs
    from rsatoolbox.rdm.rms import RMs
    from rsatoolbox.rdm.measures import PoissonCV
    from rsatoolbox.data.dataset import Dataset


def compare(
        rdm1: RMs,
        rdm2: RMs,
        method: str = 'cosine',
        v: NDArray | sparse.spmatrix | None = None,
        sigma_k: NDArray | None = None) -> NDArray:
    """Calculates the similarity between two RDMs objects using a chosen method

    Kernel matrices (RKMs) can be compared with each other using the methods
    'cosine', 'spearman', 'corr', 'kendall', 'tau-a' and 'rho-a', but not
    with RDMs.

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs

        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1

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


def compare_cosine(rdm1: RMs, rdm2: RMs) -> NDArray:
    """Calculates the cosine similarities between two RDMs objects

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist
            cosine similarity between the two RDMs

    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    sim = _cosine(vector1, vector2)
    return sim


def compare_correlation(rdm1: RMs, rdm2: RMs) -> NDArray:
    """Calculates the correlations between two RDMs objects

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist:
            correlations between the two RDMs

    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    # compute by subtracting the mean and then calculating cosine similarity
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine(vector1, vector2)
    return sim


def compare_cosine_cov_weighted(
        rdm1: RDMs,
        rdm2: RDMs,
        v: NDArray | sparse.spmatrix | None = None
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
    _reject_rkms(rdm1, rdm2, 'The whitened cosine similarity')
    vector1, vector2, include = _comparable_vectors(
        rdm1, rdm2, exclude=_frame_pair(rdm1) | _frame_pair(rdm2))
    sim = _cosine_cov_weighted(vector1, vector2, v, include)
    return sim


def compare_correlation_cov_weighted(
        rdm1: RDMs,
        rdm2: RDMs,
        v: NDArray | sparse.spmatrix | None = None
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
    _reject_rkms(rdm1, rdm2, 'The whitened correlation')
    vector1, vector2, include = _comparable_vectors(
        rdm1, rdm2, exclude=_frame_pair(rdm1) | _frame_pair(rdm2))
    # compute by subtracting the mean and then calculating cosine similarity
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine_cov_weighted(vector1, vector2, v, include)
    return sim


def compare_spearman(rdm1: RMs, rdm2: RMs) -> NDArray:
    """Calculates the spearman rank correlation coefficient between
    two RDMs objects (fast, but inadequate if any of the models predicts
    some tied dissimilarities)

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist:
            rank correlations between the two RDMs

    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    vector1 = np.apply_along_axis(scipy.stats.rankdata, 1, vector1)
    vector2 = np.apply_along_axis(scipy.stats.rankdata, 1, vector2)
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    sim = _cosine(vector1, vector2)
    return sim


def compare_rho_a(rdm1: RMs, rdm2: RMs) -> NDArray:
    """Calculates the spearman rank correlation coefficient under random tie
    breaking between two RDMs objects, specifically an analytical
    solution for the expected value thereof (fast and appropriate in general,
    even when some or all models predict some tied dissimilarities)

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist:
            rank correlations between the two RDMs

    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    vector1 = np.apply_along_axis(scipy.stats.rankdata, 1, vector1)
    vector2 = np.apply_along_axis(scipy.stats.rankdata, 1, vector2)
    vector1 = vector1 - np.mean(vector1, 1, keepdims=True)
    vector2 = vector2 - np.mean(vector2, 1, keepdims=True)
    n = vector1.shape[1]
    sim = np.einsum('ij,kj->ik', vector1, vector2) / (n ** 3 - n) * 12
    return sim


def compare_kendall_tau(rdm1: RMs, rdm2: RMs) -> NDArray:
    """Calculates the conventional Kendall rank correlation coefficient
    (i.e. Kendall-tau b) between two RDMs objects (slow and inadequate if any
    of the models predicts some tied dissimilarities). We here use the
    implementation from scipy.

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist:
            kendall-tau correlation between the two RDMs
    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    sim = _all_combinations(vector1, vector2, _kendall_tau)
    return sim


def compare_kendall_tau_a(rdm1: RMs, rdm2: RMs) -> NDArray[float64]:
    """Calculates the Kendall rank correlation coefficient without tie
    adjustment in the denominator (i.e. Kendall-tau a) between two RDMs objects
    (slow and appropriate in general, even when some or all models predict
    some tied dissimilarities). We here use the implementation from scipy.

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs):
            first set of RDMs or RKMs
        rdm2 (rsatoolbox.rdm.rms.RMs):
            second set, of the same kind as rdm1
    Returns:
        numpy.ndarray: dist:
            kendall-tau a between the two RDMs
    """
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    sim = _all_combinations(vector1, vector2, _tau_a)
    return sim


def compare_neg_riemannian_distance(
        rdm1: RDMs, rdm2: RDMs, sigma_k: NDArray | None = None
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
    _reject_rkms(rdm1, rdm2, 'The negative Riemannian distance')
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    n_cond = _get_n_from_length(vector1.shape[1])
    if sigma_k is None:
        sigma_k = np.eye(n_cond)
    P = np.block([-1*np.ones((n_cond - 1, 1)), np.eye(n_cond - 1)])
    sigma_k_hat = P@sigma_k@P.T
    # construct RDM to 2nd-moment (G) transformation
    pairs = pairwise_contrast(np.arange(n_cond-1))
    pairs[pairs == -1] = 1
    T = np.block([
        [np.eye(n_cond - 1), np.zeros((n_cond-1, vector1.shape[1] - n_cond + 1))],
        [0.5 * pairs, np.diag(-0.5 * np.ones(vector1.shape[1] - n_cond + 1))]])
    vec_G1 = vector1@np.transpose(T)
    vec_G2 = vector2@np.transpose(T)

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
    _reject_rkms(rdm1, rdm2, 'The Bures similarity')
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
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
    _reject_rkms(rdm1, rdm2, 'The Bures metric')
    vector1, vector2, _ = _comparable_vectors(rdm1, rdm2)
    G1, _, _ = batch_to_matrices(-vector1 / 2)
    G2, _, _ = batch_to_matrices(-vector2 / 2)
    s1 = np.mean(G1, 1, keepdims=True)
    G1 = G1 - s1 - np.transpose(s1, (0, 2, 1)) + np.mean(s1, 2, keepdims=True)
    s2 = np.mean(G2, 1, keepdims=True)
    G2 = G2 - s2 - np.transpose(s2, (0, 2, 1)) + np.mean(s2, 2, keepdims=True)
    sim = _all_combinations(G1, G2, _sq_bures_metric_first_way)
    return sim


def _all_combinations(
        vectors1: NDArray,
        vectors2: NDArray,
        func: Callable,
        *args,
        **kwargs,
) -> NDArray:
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


def _cosine_cov_weighted_slow(
        vector1: NDArray,
        vector2: NDArray,
        v: NDArray | sparse.spmatrix,
        include: NDArray | None = None) -> NDArray:
    """computes the cosine similarities between two sets of vectors
    after whitening by their covariance.

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector2 (numpy.ndarray):
            second vectors (2D)
        v (numpy.ndarray or scipy.sparse.spmatrix):
            variance-covariance matrix of the dissimilarity estimates, for the
            full RDM vectors (before NaN entries were removed), as computed
            by get_v. Required: this path is for a V supplied by the caller;
            without one, _cosine_cov_weighted uses the faster equivalent
            computation for the default V.
        include (numpy.ndarray):
            boolean vector over the RDM entries, True for the entries used:
            not NaN and not excluded, as returned by _comparable_vectors

    Returns:
        numpy.ndarray: n_vectors1 x n_vectors2 cosine similarities, one for
            each pair of a vector from vector1 and one from vector2

    """
    if include is not None:
        v = v[include][:, include]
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


def _cosine_cov_weighted(
        vector1: NDArray,
        vector2: NDArray,
        v: NDArray | sparse.spmatrix | None = None,
        include: NDArray | None = None) -> NDArray:
    """computes the cosine angles between two sets of vectors
    weighted by the covariance
    If no covariance is given this is computed using the linear CKA,
    which is equivalent in this case and faster to compute.
    Otherwise reverts to _cosine_cov_weighted_slow.

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector2 (numpy.ndarray):
            second vectors (2D)
        v (numpy.ndarray or scipy.sparse.spmatrix):
            variance-covariance matrix between dissimilarity estimates
        include (numpy.ndarray):
            boolean vector over the RDM entries, True for the entries used:
            not NaN and not excluded, as returned by _comparable_vectors.
            Defaults to all entries.

    Returns:
        numpy.ndarray: n_vectors1 x n_vectors2 cosine similarities, one for
            each pair of a vector from vector1 and one from vector2

    """
    if v is not None:
        cos = _cosine_cov_weighted_slow(vector1, vector2, v=v, include=include)
    else:
        if include is None:
            include = np.ones(vector1[0].shape, bool)
        # Compute the extended version of RDM vectors in whitened space
        vector1_m = _cov_weighting(vector1, include)
        vector2_m = _cov_weighting(vector2, include)
        cos = _cosine(vector1_m, vector2_m)
    return cos


def _cov_weighting(vector: NDArray, include: NDArray, use_sparse: bool | None = None):
    """Transforms an array of RDM vectors in to representation
    in which the elements are isotropic. This is a stretched-out
    second moment matrix, with the diagonal elements appended.
    To account for the fact that the off-diagonal elements are
    only there once, they are multipled by 2

    Args:
        vector (numpy.ndarray):
            RDM vectors (2D) N x n_dist
        include (numpy.ndarray):
            boolean vector over the full RDM entries, True for the entries
            present in vector

    Returns:
        vector_w:
            weighted vectors (M x n_dist + n_cond)

    """
    N, n_dist = vector.shape
    n_cond = _get_n_from_length(include.shape[0])
    vector_w = -0.5 * np.c_[vector, np.zeros((N, n_cond))]
    if use_sparse is None:
        SPARSE_THRESHOLD = 100  # threshold for switching to sparse matrices
        use_sparse = (n_cond >= SPARSE_THRESHOLD)
    if use_sparse and not np.all(include):
        # use sparse float indicator matrices
        rowI, colI = row_col_indicator_g_sparse(n_cond, dtype=np.float64)  # type: ignore
    elif use_sparse:
        rowI, colI = row_col_indicator_g(n_cond)  # use dense indicator matrices
    else:
        rowI, colI = row_col_indicator_g(n_cond)  # use dense indicator matrices
    sumI = rowI + colI
    if np.all(include):
        # column and row means
        m = vector_w @ sumI / n_cond
        # Overall mean
        mm = np.sum(vector_w * 2, axis=1, keepdims=True) / (n_cond * n_cond)
        # subtract the column and row means and add overall mean
        vector_w = vector_w - m @ sumI.T + mm
    else:
        include_ext = np.concatenate((include, np.ones(n_cond, bool)))
        sumI = sumI[np.where(include_ext)[0]]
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


def _cosine(vector1: NDArray, vector2: NDArray) -> NDArray:
    """computes the cosine angles between two sets of vectors

    Args:
        vector1 (numpy.ndarray):
            first vectors (2D)
        vector2 (numpy.ndarray):
            second vectors (2D)
    Returns:
        numpy.ndarray: n_vectors1 x n_vectors2 cosine similarities, one for
            each pair of a vector from vector1 and one from vector2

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


def _riemannian_distance(vec_G1: NDArray, vec_G2: NDArray, sigma_k: NDArray) -> float:
    """computes the Riemannian distance between two vectorized second moments

    Args:
        vec_G1 (numpy.ndarray):
            first vectorized second-moment
        vec_G2 (numpy.ndarray):
            second vectorized second-moment
        sigma_k (numpy.ndarray):
            pattern covariance, for the differences to the first condition

    Returns:
        neg_riem (float):
            negative riemannian distance
    """
    n_cond = _get_n_from_length(len(vec_G1))
    G1 = np.diag(vec_G1[0:(n_cond-1)])+squareform(vec_G1[(n_cond-1):len(vec_G1)])
    G2 = np.diag(vec_G2[0:(n_cond-1)])+squareform(vec_G2[(n_cond-1):len(vec_G2)])

    def fun(theta: NDArray):

        return np.sqrt((np.log(linalg.eigvalsh(
            np.exp(theta[0]) * G1 + np.exp(theta[1]) * sigma_k, G2))**2).sum())
    theta = minimize(fun, (0, 0), method='Nelder-Mead')
    neg_riem = -1 * theta.fun
    return neg_riem


def _kendall_tau(vector1: NDArray, vector2: NDArray) -> float:
    """computes the kendall-tau between two vectors

    Args:
        vector1 (numpy.ndarray):
            first vector
        vector2 (numpy.ndarray):
            second vector
    Returns:
        tau (float):
            kendall-tau

    """
    tau = scipy.stats.kendalltau(vector1, vector2).correlation
    return tau


def _tau_a(vector1: NDArray, vector2: NDArray) -> float:
    """computes kendall-tau a between two vectors
    based on modifying scipy.stats.kendalltau

    Args:
        vector1 (numpy.ndarray):
            first vector
        vector2 (numpy.ndarray):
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
    xtie, _, _ = _count_rank_tie(vector1)     # ties in x, stats
    ytie, _, _ = _count_rank_tie(vector2)     # ties in y, stats
    tot = (size * (size - 1)) // 2
    # Note that tot = con + dis + (xtie - ntie) + (ytie - ntie) + ntie
    #               = con + dis + xtie + ytie - ntie
    con_minus_dis = tot - xtie - ytie + ntie - 2 * dis
    tau = con_minus_dis / tot
    # Limit range to fix computational errors
    tau = min(1., max(-1., tau))
    return tau


def _sort_and_rank(vector1: NDArray, vector2: NDArray) -> tuple[NDArray, NDArray]:
    """does the sort and rank step of the _tau calculation"""
    perm = np.argsort(vector2, kind='mergesort')
    vector1 = vector1[perm]
    vector2 = vector2[perm]
    vector2 = np.r_[True, vector2[1:] != vector2[:-1]].cumsum(dtype=np.intp)
    return vector1, vector2


def _count_rank_tie(ranks: NDArray):
    """ counts tied ranks for kendall-tau calculation"""
    cnt = np.bincount(ranks).astype('int64', copy=False)
    cnt = cnt[cnt > 1]
    return ((cnt * (cnt - 1) // 2).sum(),
            (cnt * (cnt - 1.) * (cnt - 2)).sum(),
            (cnt * (cnt - 1.) * (2*cnt + 5)).sum())


_EUCLIDEAN_LIKE = (
    'squared euclidean', 'euclidean', 'squared mahalanobis', 'mahalanobis', 'crossnobis')


def get_v(
        n_cond: int | None = None,
        sigma_k: NDArray | None = None,
        rdm: RDMs | None = None,
        rdm_mask: NDArray | None = None,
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
            The signal-dependent part of V derived here holds for squared Euclidean,
            squared Mahalanobis and crossnobis distances. For other measures it warns;
            for crossvalidated Poisson RDMs use get_v_poisson instead.
        rdm_mask(np.array): n_cond x n_cond symmetric mask of the distances whose
            signal-dependent part enters V: 1 to keep a distance, 0 to drop it.
            The rows of the contrast matrix for the dropped pairs are set to zero
            in the signal term (framed RSA preprint, Methods, p. 15), so V entries
            that involve a dropped distance keep only their noise term. The other
            entries still use every distance of the RDM.
            E.g. rdm.get_framing_mask() for framed RDMs. Requires rdm.

    Without rdm, V holds only the signal-independent term, the V of distances
    whose true value is zero. Up to a scale factor, which the whitened
    comparisons ignore, this is also the V of crossvalidated Poisson distances
    (poisson_cv) when all conditions have the same rates.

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
    if rdm is not None and rdm.dissimilarity_measure is not None \
            and rdm.dissimilarity_measure not in _EUCLIDEAN_LIKE:
        warnings.warn(
            f'get_v(rdm=) derives the signal-dependent part of V for squared Euclidean, '
            f'squared Mahalanobis and crossnobis distances, not for '
            f'{rdm.dissimilarity_measure!r}. For crossvalidated Poisson RDMs, use '
            'get_v_poisson; get_v without rdm gives the V of zero true distances.')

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
    c_signal = c_mat
    if rdm_mask is not None:
        # zero the contrasts of the dropped pairs, in the order of the RDM vectors
        keep = rdm_mask[np.triu_indices(n_cond, 1)].astype(float)
        c_signal = scipy.sparse.diags(keep) @ c_mat
    v_noise = xi.multiply(xi).tocsc() / n_fold
    v_signal = -xi.multiply(c_signal @ D @ c_signal.transpose()).tocsc()

    V = v_signal + v_noise
    return V


def get_v_poisson(
        dataset: Dataset,
        descriptor: str,
        cv_descriptor: str | None = None,
        method: PoissonCV | None = None,
        noise: str = 'poisson',
) -> spmatrix:
    """Estimates V for crossvalidated Poisson RDMs (method='poisson_cv')

    V is the covariance of the errors of the distances that
    calc_rdm(dataset, method=method, descriptor=descriptor,
    cv_descriptor=cv_descriptor) returns, with the pairs of conditions in the
    same order. Unlike crossnobis, the error of a Poisson distance depends on
    the rates of the conditions themselves, not only on their distances, so V
    is computed from the dataset rather than from the RDM.

    The formula is a first-order (delta method) expansion of the logarithm
    around the rates. Each condition's rates are estimated from all of its
    measurements; distances between two conditions with equal rates are
    unbiased, others are slightly biased. The formula assumes that every
    condition has the same number of measurements in every fold, and it is
    accurate when the expected count of each channel summed over the training
    folds is large (tens or more). The priors of method enter both the rate
    estimates and the logarithm.

    Frame patterns (see Dataset.frame) are constructed rather than measured,
    so they get zero noise. The distance between the two frame patterns then
    has a zero row in V, and the whitened comparisons leave it out. As for
    get_v, the frame is treated as fixed: V leaves out that the value c was
    itself computed from the data.

    Args:
        dataset (rsatoolbox.data.Dataset): the measurements, e.g. spike counts
        descriptor (str): obs descriptor that defines the conditions
        cv_descriptor (str): obs descriptor that defines the folds; by
            default, as for calc_rdm, the i-th measurement of each condition
            forms fold i
        method (PoissonCV): the measure, with its priors (default: PoissonCV())
        noise (str): the noise model of a single measurement.
            'poisson': variance equal to the mean, which requires raw counts.
            'empirical': each condition's variance per channel is estimated
            from the measurements: from the spread within folds if the
            condition has at least two measurements in every fold, otherwise
            from the spread of the fold means. This allows overdispersion and any
            units, at the price of a noisier V.

    Returns:
        v (sparse matrix): n_pairs x n_pairs covariance of the distance estimates

    Raises:
        ValueError: if method is not a PoissonCV measure, noise is unknown, a
            condition is missing from a fold, a measurement is not finite, a
            training rate plus prior is not positive, a condition mixes
            measured and frame observations, or noise='poisson' meets
            negative measurements
    """
    from rsatoolbox.rdm.measures import PoissonCV
    if method is None:
        method = PoissonCV()
    if not isinstance(method, PoissonCV):
        raise ValueError('get_v_poisson needs a PoissonCV measure as method')
    if noise not in ('poisson', 'empirical'):
        raise ValueError(f"noise must be 'poisson' or 'empirical', not {noise!r}")
    stats = _poisson_fold_stats(dataset, descriptor, cv_descriptor)
    fold_means, counts, is_frame, _ = stats
    n_fold, n_cond, n_channel = fold_means.shape
    rates = np.einsum('fk,fkp->kp', counts, fold_means) / counts.sum(axis=0)[:, None]
    prior = method.prior_lambda * method.prior_weight
    scale = 1 / (1 + method.prior_weight)  # slope of the regularized rates
    if not np.all(np.isfinite(dataset.measurements)):
        raise ValueError('get_v_poisson needs finite measurements')
    # the distances take the log of the training rates of every fold
    totals = np.einsum('fk,fkp->kp', counts, fold_means)
    train = (totals - counts[..., None] * fold_means) \
        / (counts.sum(axis=0) - counts)[..., None]
    if np.any(train + prior <= 0):
        raise ValueError(
            'Every training rate plus prior_lambda * prior_weight must be positive, as the '
            'distances take its logarithm; for framed data, the all-zero pattern needs a prior.')
    variance = _poisson_noise(dataset.measurements, stats, rates, noise)
    variance[is_frame] = 0
    slope_log = np.where(is_frame[:, None], 0, 1 / (rates + prior))
    log_rates = np.log((rates + prior) * scale)
    norm = n_fold * n_channel ** 2
    v_signal = _poisson_v_signal(scale * rates, log_rates, variance, slope_log, scale)
    v_noise = _poisson_v_noise(variance, slope_log, scale) / (n_fold - 1)
    return ((v_signal + v_noise) / norm).tocsc()


def _poisson_v_signal(
        reg_rates: NDArray,
        log_rates: NDArray,
        variance: NDArray,
        slope_log: NDArray,
        scale: float,
):
    """Signal-dependent term of the Poisson V, times n_fold * n_channel ** 2

    Sum over conditions c of s_c * g_ij^T Sigma_c g_kl, with the gradient
    g_ij = scale * (log rate difference) + (rate difference) * slope of the
    log at c, and s_c the product of the signs of c in the two pairs.
    """
    n_cond = len(reg_rates)
    i_pair, j_pair = np.triu_indices(n_cond, 1)
    rows, cols, vals = [], [], []
    for c in np.flatnonzero(variance.any(axis=1)):
        idx = np.flatnonzero((i_pair == c) | (j_pair == c))  # pairs that contain c
        sign = np.where(i_pair[idx] == c, 1., -1.)
        i, j = i_pair[idx], j_pair[idx]
        grad = scale * (log_rates[i] - log_rates[j]) + (reg_rates[i] - reg_rates[j]) * slope_log[c]
        block = (grad * variance[c]) @ grad.T * np.outer(sign, sign)
        rows.append(np.repeat(idx, len(idx)))
        cols.append(np.tile(idx, len(idx)))
        vals.append(block.ravel())
    n_pair = len(i_pair)
    if not vals:
        return sparse.csc_matrix((n_pair, n_pair))
    return sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_pair, n_pair)).tocsc()


def _poisson_v_noise(variance: NDArray, slope_log: NDArray, scale: float):

    """Signal-independent term of the Poisson V, tr(WU) + tr(X^2), times n_fold * n_channel ** 2

    Two different pairs that share condition c get 2 * scale^2 * sum((var_c * slope_c)^2);
    a pair (i, j) with itself gets the sum of that for i and j plus
    scale^2 * sum(var_i * var_j * (slope_i + slope_j)^2).
    """
    n_cond = len(variance)
    i_pair, j_pair = np.triu_indices(n_cond, 1)
    shared = 2 * scale ** 2 * np.sum((variance * slope_log) ** 2, axis=1)
    abs_c = abs(pairwise_contrast_sparse(np.arange(n_cond)))
    extra = scale ** 2 * np.sum(
        variance[i_pair] * variance[j_pair] * (slope_log[i_pair] + slope_log[j_pair]) ** 2,
        axis=1)
    return (abs_c @ sparse.diags(shared) @ abs_c.T + sparse.diags(extra)).tocsc()


def _poisson_fold_stats(
        dataset: Dataset,
        descriptor: str,
        cv_descriptor: str | None,
) -> tuple[NDArray, NDArray, NDArray, tuple[NDArray, NDArray]]:
    """Group the measurements by fold and condition

    Returns the mean of each condition in each fold (fold x condition x
    channel), the number of measurements behind each mean (fold x condition),
    which conditions are frame patterns, and the fold and condition index of
    every observation. Conditions are sorted by label, as calc_rdm sorts them.
    """
    labels = np.asarray(dataset.obs_descriptors[descriptor])
    if cv_descriptor is None:
        from rsatoolbox.rdm.calc import _gen_default_cv_descriptor
        folds = _gen_default_cv_descriptor(dataset, descriptor)
    else:
        folds = np.asarray(dataset.obs_descriptors[cv_descriptor])
    conds, i_cond = np.unique(labels, return_inverse=True)
    fold_values, i_fold = np.unique(folds, return_inverse=True)
    i_cond, i_fold = i_cond.ravel(), i_fold.ravel()
    if len(fold_values) < 2:
        raise ValueError('get_v_poisson needs at least two folds')
    counts = np.zeros((len(fold_values), len(conds)))
    np.add.at(counts, (i_fold, i_cond), 1)
    if np.any(counts == 0):
        raise ValueError('Every condition must be measured in every fold')
    if np.any(counts != counts[0]):
        warnings.warn('get_v_poisson assumes the same number of measurements of a condition '
                      'in every fold; with unequal folds V is approximate.')
    sums = np.zeros((len(fold_values), len(conds), dataset.n_channel))
    np.add.at(sums, (i_fold, i_cond), dataset.measurements)
    is_frame = np.zeros(len(conds), bool)
    if 'framing' in dataset.obs_descriptors:
        constructed = np.asarray(dataset.obs_descriptors['framing']) != 'original'
        n_constructed = np.bincount(i_cond, weights=constructed, minlength=len(conds))
        is_frame = n_constructed == counts.sum(axis=0)
        if np.any((n_constructed > 0) & ~is_frame):
            raise ValueError('A condition mixes measured observations and frame patterns; '
                             'use the descriptor the dataset was framed by')
    return sums / counts[..., None], counts, is_frame, (i_fold, i_cond)


def _poisson_noise(measurements: NDArray, stats: tuple, rates: NDArray, noise: str) -> NDArray:
    """Variance of the mean of one fold, per condition and channel"""
    fold_means, counts, _, (i_fold, i_cond) = stats
    per_fold = counts.mean(axis=0)[:, None]
    if noise == 'poisson':
        if np.any(measurements < 0):
            raise ValueError("noise='poisson' needs counts; the measurements have negative "
                             "values. Use noise='empirical' for other data.")
        return rates / per_fold
    # conditions with at least two measurements in every fold: the spread around
    # the mean of the condition in the measurement's own fold; others: the spread
    # of the fold means
    replicated = np.all(counts >= 2, axis=0)
    squares = np.zeros(fold_means.shape[1:])
    np.add.at(squares, i_cond, (measurements - fold_means[i_fold, i_cond]) ** 2)
    dof = np.maximum(counts.sum(axis=0) - counts.shape[0], 1)[:, None]
    return np.where(replicated[:, None], squares / dof / per_fold,
                    np.var(fold_means, axis=0, ddof=1))


def _reject_rkms(rdm1: RMs, rdm2: RMs, comparison: str) -> None:
    """Raises a NotImplementedError for a comparison that only works for RDMs

    Args:
        rdm1: first set of RDMs or RKMs
        rdm2: second set of RDMs or RKMs
        comparison (str): the name of the comparison, for the error message
    """
    from rsatoolbox.rdm.rkms import RKMs
    if isinstance(rdm1, RKMs) or isinstance(rdm2, RKMs):
        raise NotImplementedError(f'{comparison} is not implemented for kernel matrices (RKMs)')


def _comparable_vectors(
        rdm1: RMs | NDArray,
        rdm2: RMs | NDArray,
        exclude: NDArray | None = None,
        ) -> tuple[NDArray, NDArray, NDArray]:
    """Gets the vectors of two sets of RDMs or RKMs, ready to compare

    Args:
        rdm1 (rsatoolbox.rdm.rms.RMs or numpy.ndarray):
            first set of RDMs or RKMs, or their vectors
        rdm2 (rsatoolbox.rdm.rms.RMs or numpy.ndarray):
            second set, of the same kind as rdm1
        exclude (numpy.ndarray):
            optional boolean vector of entries to leave out, like NaNs

    Raises:
        TypeError: if RDMs are compared with kernel matrices (RKMs)
        ValueError: if the vectors differ in length, or have NaNs in
            different places
    """
    from rsatoolbox.rdm.rkms import RKMs
    if isinstance(rdm1, RKMs) != isinstance(rdm2, RKMs):
        raise TypeError('RDMs and kernel matrices (RKMs) cannot be compared with each other')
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
    include = ~np.isnan(vector1).any(axis=0)
    if not np.all(include == ~np.isnan(vector2).any(axis=0)):
        # Only raise error when rdm1 and rdm2 conflict
        raise ValueError('rdm1 and rdm2 have different nan positions')
    if exclude is not None:
        include = include & ~exclude
    vector1_no_nan = vector1[:, include].reshape(vector1.shape[0], -1)
    vector2_no_nan = vector2[:, include].reshape(vector2.shape[0], -1)
    return vector1_no_nan, vector2_no_nan, include


def _parse_input_rdms(
        rdm1: RMs | NDArray,
        rdm2: RMs | NDArray,
        exclude: NDArray | None = None,
        ) -> tuple[NDArray, NDArray, NDArray]:
    """Deprecated: renamed to _comparable_vectors; will be removed in rsatoolbox 1.1"""
    warnings.warn(
        '_parse_input_rdms is deprecated and will be removed in rsatoolbox 1.1; '
        'use _comparable_vectors instead',
        DeprecationWarning, stacklevel=2)
    return _comparable_vectors(rdm1, rdm2, exclude)


def _frame_pair(rdm: RDMs | NDArray) -> NDArray:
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


def _sq_bures_metric_first_way(A: NDArray, B: NDArray):
    va, ua = np.linalg.eigh(A)
    Asq = ua @ (np.sqrt(np.maximum(va[:, None], 0.0)) * ua.T)
    return (
        np.trace(A) + np.trace(B)
        - 2 * np.sum(np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(Asq @ B @ Asq))))
    )


def _sq_bures_metric_second_way(A: NDArray, B: NDArray):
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


def _bures_similarity_first_way(A: NDArray, B: NDArray):
    va, ua = np.linalg.eigh(A)
    Asq = ua @ (np.sqrt(np.maximum(va[:, None], 0.0)) * ua.T)
    num = np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh(Asq @ B @ Asq), 0.0)))
    denom = np.sqrt(np.trace(A) * np.trace(B))
    return num / denom


def _bures_similarity_second_way(A: NDArray, B: NDArray):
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
