#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parameter fitting methods for models."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple, Union
import numpy as np
import scipy.optimize as opt
import scipy.sparse
from rsatoolbox.rdm import compare
from rsatoolbox.util.matrix import get_v
from rsatoolbox.util.pooling import pool_rdm
from rsatoolbox.util.rdm_utils import _parse_nan_vectors
if TYPE_CHECKING:
    from rsatoolbox.model.model import Model
    from rsatoolbox.rdm.rdms import RDMs


class Fitter:
    """Object to specify a fitting function and parameters.

    Effectively this gives the user a convenient way to specify fitting
    functions with different settings than the defaults.

    Create this object with the fitting function to use and additional
    keyword arguments for settings you wish to change. The resulting
    object then behaves as the fitting function itself with the
    keyword arguments set to the different values provided at object
    creation.

    Example:
        generate Fitter-object for ridge regression:

        ::

            fit = pyrsa.model.Fitter(pyrsa.model.fit_regress, ridge_weight=1)

        the resulting object 'fit' now does the same as
        pyrsa.model.fit_regress when run with the additional argument
        ``ridge_weight=1``, i.e. the following two lines now yield equal results:

        ::

            fit(model, data)
            pyrsa.model.fit_regress(model, data, ridge_weight=1)

    For a general introduction to flexible models see demo_flex.
    """

    def __init__(self, fit_fun: Callable, **kwargs: Any) -> None:
        """Stores the fitting function and the keyword arguments to set."""
        self.fit_fun = fit_fun
        self.kwargs = kwargs

    def __call__(self, model: Model, data: RDMs, *args: Any,
                 **more_args: Any) -> Union[np.ndarray, int]:
        """Calls the fitting function with the stored keyword arguments.

        Args:
            model (Model): model to be fit.
            data (RDMs): Data to fit to.
            *args: further positional arguments for the fitting function.
            **more_args: further keyword arguments for the fitting function.

        Returns:
            Union[np.ndarray, int]: the fitted parameters.
        """
        return self.fit_fun(model, data, *args, **more_args, **self.kwargs)


def fit_mock(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        sigma_k: Optional[np.ndarray] = None) -> np.ndarray:
    """Formally acceptable fitting method which always returns a vector of zeros.

    Args:
        model (Model): model to be fit.
        data (RDMs): Data to fit to.
        method (str, optional): Evaluation method. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): Which patterns are sampled.
            Default is None.
        pattern_descriptor (str, optional): Which descriptor is used.
            Default is None.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.

    Returns:
        np.ndarray: parameter vector of zeros.
    """
    return np.zeros(model.n_param)


def fit_select(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        sigma_k: Optional[np.ndarray] = None) -> int:
    """Fits selection models by choosing the rdm with the best performance.

    Each rdm is evaluated and the one with best performance is selected.
    Works only for ModelSelect.

    Args:
        model (Model): model to be fit.
        data (RDMs): Data to fit to.
        method (str, optional): Evaluation method. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): Which patterns are sampled.
            Default is None.
        pattern_descriptor (str, optional): Which descriptor is used.
            Default is None.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.

    Returns:
        int: index of the selected rdm.
    """
    evaluations = np.zeros(model.n_rdm)
    for i_rdm in range(model.n_rdm):
        pred = model.predict_rdm(i_rdm)
        if not (pattern_idx is None or pattern_descriptor is None):
            pred = pred.subsample_pattern(pattern_descriptor, pattern_idx)
        evaluations[i_rdm] = np.mean(
            compare(pred, data, method=method, sigma_k=sigma_k))
    theta = np.argmax(evaluations)
    return theta


def fit_optimize(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        sigma_k: Optional[np.ndarray] = None,
        ridge_weight: float = 0,
        normalize: bool = True) -> np.ndarray:
    """Fitting theta using optimization.

    Currently allowed for ModelWeighted only.

    Args:
        model (Model): model to be fit.
        data (RDMs): Data to fit to.
        method (str, optional): Evaluation method. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): Which patterns are sampled.
            Default is None.
        pattern_descriptor (str, optional): Which descriptor is used.
            Default is None.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.
        ridge_weight (float, optional): weight for the ridge-regularisation
            of the regression. The weight is in comparison to the final
            regression problem on the appropriately normalized regressors.
            Default is 0.
        normalize (bool, optional): whether to normalize the theta vector.
            If true, theta is normalized to norm 1. This is sensible for many
            models where the norm of theta does not vary the loss.
            Default is True.

    Returns:
        np.ndarray: theta, parameter vector for the model.
    """
    def _loss_opt(theta: np.ndarray) -> float:
        """Loss as a function of theta only."""
        return _loss(theta, model, data, method=method,
                     pattern_idx=pattern_idx,
                     pattern_descriptor=pattern_descriptor,
                     sigma_k=sigma_k, ridge_weight=ridge_weight)
    thetas = []
    losses = []
    for _ in range(2 * model.n_param):
        theta0 = np.random.rand(model.n_param)
        theta = opt.minimize(
            _loss_opt,
            theta0,
            method='BFGS',
            tol=0.000001
        )
        thetas.append(theta.x)
        losses.append(theta.fun)
    id = np.argmin(losses)
    theta = thetas[id]
    if not normalize:
        return theta.flatten()
    norm = np.sum(theta ** 2)
    if norm == 0:
        return theta.flatten()
    return theta.flatten() / np.sqrt(norm)


def fit_optimize_positive(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        sigma_k: Optional[np.ndarray] = None,
        ridge_weight: float = 0,
        normalize: bool = True) -> np.ndarray:
    """Fitting theta using optimization enforcing positive weights.

    Currently allowed for ModelWeighted only.

    Args:
        model (Model): model to be fit.
        data (RDMs): Data to fit to.
        method (str, optional): Evaluation method. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): Which patterns are sampled.
            Default is None.
        pattern_descriptor (str, optional): Which descriptor is used.
            Default is None.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.
        ridge_weight (float, optional): weight for the ridge-regularisation
            of the regression. The weight is in comparison to the final
            regression problem on the appropriately normalized regressors.
            Default is 0.
        normalize (bool, optional): whether to normalize the theta vector.
            If true, theta is normalized to norm 1. This is sensible for many
            models where the norm of theta does not vary the loss.
            Default is True.

    Returns:
        np.ndarray: theta, parameter vector for the model.
    """
    def _loss_opt(theta: np.ndarray) -> float:
        """Loss as a function of the square root of theta."""
        return _loss(theta ** 2, model, data, method=method,
                     pattern_idx=pattern_idx,
                     pattern_descriptor=pattern_descriptor,
                     sigma_k=sigma_k, ridge_weight=ridge_weight)
    theta0 = np.zeros(model.n_param)
    thetas = [theta0]
    losses = [_loss_opt(theta0)]
    theta0 = np.random.rand(model.n_param)
    theta = opt.minimize(
        fun=_loss_opt,
        x0=theta0,
        method='BFGS',
        tol=0.000001
    )
    thetas.append(theta.x)
    losses.append(theta.fun)
    for i in range(model.n_param):
        theta0 = np.ones(model.n_param) * 0.001
        theta0[i] = 1
        theta = opt.minimize(
            fun=_loss_opt,
            x0=theta0,
            method='BFGS',
            tol=0.000001
        )
        thetas.append(theta.x)
        losses.append(theta.fun)
    id = np.argmin(losses)
    theta = thetas[id] ** 2
    if not normalize:
        return theta.flatten()
    norm = np.sum(theta ** 2)
    if norm == 0:
        return theta.flatten()
    return theta.flatten() / np.sqrt(norm)


def fit_interpolate(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        sigma_k: Optional[np.ndarray] = None) -> np.ndarray:
    """Fitting theta using bisection optimization.

    Allowed for ModelInterpolate only.

    Args:
        model (Model): model to be fit.
        data (RDMs): Data to fit to.
        method (str, optional): Evaluation method. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): Which patterns are sampled.
            Default is None.
        pattern_descriptor (str, optional): Which descriptor is used.
            Default is None.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.

    Returns:
        np.ndarray: theta, parameter vector for the model.
    """
    results = []
    for i_pair in range(model.n_rdm - 1):
        def loss_opt(w: float) -> float:
            """Loss for interpolating the current pair of rdms with weight w."""
            theta = np.zeros(model.n_param)
            theta[i_pair] = w
            theta[i_pair + 1] = 1 - w
            return _loss(theta, model, data, method=method,
                         pattern_idx=pattern_idx,
                         pattern_descriptor=pattern_descriptor,
                         sigma_k=sigma_k)
        results.append(
            opt.minimize_scalar(loss_opt, np.array([.5]),
                                method='bounded', bounds=(0, 1)))
    losses = [r.fun for r in results]
    i_pair = np.argmin(losses)
    result = results[i_pair]
    theta = np.zeros(model.n_rdm)
    theta[i_pair] = result.x
    theta[i_pair + 1] = 1 - result.x
    return theta


def fit_regress(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        ridge_weight: float = 0,
        sigma_k: Optional[np.ndarray] = None,
        normalize: bool = True) -> np.ndarray:
    """Fitting theta using linear algebra solutions to the OLS problem.

    Allowed for ModelWeighted only.
    This method first normalizes the data and model RDMs appropriately
    for the measure to be optimized. For 'cosine' similarity this is a
    normalization of the data-RDMs to vector length 1. For correlation
    the mean is removed from both model and data rdms additionally.
    Then the parameters are estimated using ordinary least squares.

    Args:
        model (Model): the model to be fit.
        data (RDMs): data to be fit.
        method (str, optional): evaluation metric. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): sampled patterns. Default is None.
        pattern_descriptor (str, optional): descriptor used for fitting.
            Default is None.
        ridge_weight (float, optional): weight for the ridge-regularisation
            of the regression. The weight is in comparison to the final
            regression problem on the appropriately normalized regressors.
            Default is 0.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.
        normalize (bool, optional): whether to normalize the theta vector.
            If true, theta is normalized to norm 1. This is sensible for many
            models where the norm of theta does not vary the loss.
            Default is True.

    Returns:
        np.ndarray: theta, parameter vector for the model.

    Raises:
        ValueError: when the method argument is invalid.
    """
    if not (pattern_idx is None or pattern_descriptor is None):
        pred = model.rdm_obj.subsample_pattern(pattern_descriptor, pattern_idx)
    else:
        pred = model.rdm_obj
    vectors = pred.get_vectors()
    data_mean = pool_rdm(data, method=method)
    y = data_mean.get_vectors()
    vectors, y, nan_idx = _parse_nan_vectors(vectors, y)
    # Normalizations
    if method == 'cosine':
        v = None
    elif method == 'corr':
        vectors = vectors - np.mean(vectors, 1, keepdims=True)
        v = None
    elif method == 'cosine_cov':
        v = get_v(pred.n_cond, sigma_k)
        v = v[nan_idx[0]][:, nan_idx[0]]
    elif method == 'corr_cov':
        vectors = vectors - np.mean(vectors, 1, keepdims=True)
        y = y - np.mean(y)
        v = get_v(pred.n_cond, sigma_k)
        v = v[nan_idx[0]][:, nan_idx[0]]
    else:
        raise ValueError('method argument invalid')
    if v is None:
        X = vectors @ vectors.T + ridge_weight * np.eye(vectors.shape[0])
        y = vectors @ y.T
    else:
        v_inv_x = np.array([scipy.sparse.linalg.cg(v, vectors[i],
                                                   atol=10 ** -9)[0]
                            for i in range(vectors.shape[0])])
        y = v_inv_x @ y.T
        X = vectors @ v_inv_x.T + ridge_weight * np.eye(vectors.shape[0])
    theta = np.linalg.solve(X, y)
    if not normalize:
        return theta.flatten()
    norm = np.sum(theta ** 2)
    if norm == 0:
        return theta.flatten()
    return theta.flatten() / np.sqrt(np.sum(theta ** 2))


def fit_regress_nn(
        model: Model, data: RDMs, method: str = 'cosine',
        pattern_idx: Optional[np.ndarray] = None,
        pattern_descriptor: Optional[str] = None,
        ridge_weight: float = 0,
        sigma_k: Optional[np.ndarray] = None,
        normalize: bool = True) -> np.ndarray:
    """Fitting theta using non-negative least squares.

    Allowed for ModelWeighted only.
    This method first normalizes the data and model RDMs appropriately
    for the measure to be optimized. For 'cosine' similarity this is a
    normalization of the data-RDMs to vector length 1. For correlation
    the mean is removed from both model and data rdms additionally.
    Then the parameters are estimated using non-negative least squares.

    Args:
        model (Model): the model to be fit.
        data (RDMs): data to be fit.
        method (str, optional): evaluation metric. Default is 'cosine'.
        pattern_idx (np.ndarray, optional): sampled patterns. Default is None.
        pattern_descriptor (str, optional): descriptor used for fitting.
            Default is None.
        ridge_weight (float, optional): weight for the ridge-regularisation
            of the regression. The weight is in comparison to the final
            regression problem on the appropriately normalized regressors.
            Default is 0.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.
        normalize (bool, optional): whether to normalize the theta vector.
            If true, theta is normalized to norm 1. This is sensible for many
            models where the norm of theta does not vary the loss.
            Default is True.

    Returns:
        np.ndarray: theta, parameter vector for the model.

    Raises:
        ValueError: when the method argument is invalid.
    """
    if not (pattern_idx is None or pattern_descriptor is None):
        pred = model.rdm_obj.subsample_pattern(pattern_descriptor, pattern_idx)
    else:
        pred = model.rdm_obj
    vectors = pred.get_vectors()
    data_mean = pool_rdm(data, method=method)
    y = data_mean.get_vectors()
    vectors, y, non_nan_mask = _parse_nan_vectors(vectors, y)
    # Normalizations
    if method == 'cosine':
        v = None
    elif method == 'corr':
        vectors = vectors - np.mean(vectors, 1, keepdims=True)
        v = None
    elif method == 'cosine_cov':
        v = get_v(pred.n_cond, sigma_k)
        v = v[non_nan_mask[0]][:, non_nan_mask[0]]
    elif method == 'corr_cov':
        vectors = vectors - np.mean(vectors, 1, keepdims=True)
        y = y - np.mean(y)
        v = get_v(pred.n_cond, sigma_k)
        v = v[non_nan_mask[0]][:, non_nan_mask[0]]
    else:
        raise ValueError('method argument invalid')
    theta, _ = _nn_least_squares(vectors.T, y[0], ridge_weight=ridge_weight, V=v)
    if not normalize:
        return theta.flatten()
    norm = np.sum(theta ** 2)
    if norm == 0:
        return theta.flatten()
    return theta.flatten() / np.sqrt(np.sum(theta ** 2))


def _loss(theta: np.ndarray, model: Model, data: RDMs,
          method: str = 'cosine', sigma_k: Optional[np.ndarray] = None,
          pattern_descriptor: Optional[str] = None,
          pattern_idx: Optional[np.ndarray] = None,
          ridge_weight: float = 0) -> float:
    """Method for calculating a loss for a model and parameter combination.

    Args:
        theta (np.ndarray): evaluated parameter value.
        model (Model): the model to be fit.
        data (RDMs): data to be fit.
        method (str, optional): evaluation metric. Default is 'cosine'.
        sigma_k (np.ndarray, optional): pattern-covariance matrix
            used only for whitened distances (ending in _cov)
            to compute the covariance matrix for rdms. Default is None.
        pattern_descriptor (str, optional): descriptor used for fitting.
            Default is None.
        pattern_idx (np.ndarray, optional): sampled patterns. Default is None.
        ridge_weight (float, optional): weight for a ridge regularisation.
            Default is 0.

    Returns:
        float: loss.
    """
    pred = model.predict_rdm(theta)
    if not (pattern_idx is None or pattern_descriptor is None):
        pred = pred.subsample_pattern(pattern_descriptor, pattern_idx)
    return -np.mean(compare(pred, data, method=method, sigma_k=sigma_k)) \
        + np.sum(theta * theta) * ridge_weight


def _nn_least_squares(A: np.ndarray, y: np.ndarray, ridge_weight: float = 0,
                      V: Optional[np.ndarray] = None
                      ) -> Tuple[np.ndarray, float]:
    """Non-negative least squares.

    Essentially scipy.optimize.nnls extended to accept a ridge_regression
    regularisation and/or a covariance matrix V.

    The algorithm is described in detail here:
    Bro, R., & Jong, S. D. (1997). A fast non-negativity-constrained
    least squares algorithm. Journal of Chemometrics, 11, 9.

    This is an active set algorithm which is somewhat optimized by
    precomputing A^T V^-1 A and A^T V y such that during the optimization
    only matrices of rank r need to be inverted.

    This is tested against the scipy solution for ridge_weight=0 and V=None.
    For other V the validation comes from fitting the same models using
    general optimization.

    Args:
        A (np.ndarray): n x p design matrix.
        y (np.ndarray): n vector of observations.
        ridge_weight (float, optional): weight of the ridge regularisation.
            Default is 0.
        V (np.ndarray, optional): n x n covariance matrix of the
            observations. Default is None, which uses the identity.

    Returns:
        tuple: (x, loss)
            x (np.ndarray): the non-negative solution.
            loss (float): the (weighted) squared error.
    """
    assert A.shape[0] == y.shape[0]
    assert y.ndim == 1
    x = np.zeros(A.shape[1])
    p = np.zeros(A.shape[1], bool)
    if V is None:
        w = A.T @ y
        ATA = A.T @ A + ridge_weight * np.eye(A.shape[1])
    else:
        V_A = np.array([scipy.sparse.linalg.cg(V, A[:, i],
                                               atol=10 ** -9)[0]
                        for i in range(A.shape[1])])
        y_V_A = V_A @ y
        w = y_V_A
        ATA = A.T @ V_A.T + ridge_weight * np.eye(A.shape[1])
    while np.max(w) > 100 * np.finfo(float).eps:
        p[np.argmax(w)] = True
        if V is None:
            s_p = np.linalg.solve(ATA[p][:, p], A[:, p].T @ y)
        else:
            s_p = np.linalg.solve(ATA[p][:, p], y_V_A[p])
        while np.any(s_p < 0):
            alphas = x[p] / (x[p] - s_p)
            alphas[s_p > 0] = 1
            i_alpha = np.argmin(alphas)
            alpha = alphas[i_alpha]
            x[p] = x[p] + alpha * (s_p - x[p])
            i_alpha = np.where(p)[0][i_alpha]
            x[i_alpha] = 0
            p[i_alpha] = False
            if V is None:
                s_p = np.linalg.solve(ATA[p][:, p], A[:, p].T @ y)
            else:
                s_p = np.linalg.solve(ATA[p][:, p], y_V_A[p])
        x[p] = s_p
        if V is None:
            w = A.T @ y - ATA @ x
        else:
            w = y_V_A - ATA @ x
    if V is None:
        loss = np.sum((y - A @ x) ** 2)
    else:
        loss = (y - A @ x).T @ V @ (y - A @ x)
    return x, loss
