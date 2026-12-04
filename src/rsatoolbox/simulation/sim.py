#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Functions for data simulation of a specific RSA model.

make_design: creates design and condition vectors for an fMRI design.

make_dataset: creates a data set based on an RDM model.

@author: jdiedrichsen
"""
from __future__ import annotations

from typing import List, Optional, TYPE_CHECKING
import numpy as np
import scipy.stats as ss
import scipy.linalg as sl
from scipy.spatial.distance import squareform
import rsatoolbox

if TYPE_CHECKING:
    from rsatoolbox.model import Model
    from rsatoolbox.data import Dataset


def make_design(n_cond: int, n_part: int) -> tuple[np.ndarray, np.ndarray]:
    """Makes a simple fMRI design with n_cond conditions, each measured n_part times.

    Args:
        n_cond (int): Number of conditions.
        n_part (int): Number of partitions.

    Returns:
        tuple: (cond_vec, part_vec)
            cond_vec (np.ndarray): n_obs vector with condition.
            part_vec (np.ndarray): n_obs vector with partition.
    """
    p = np.array(range(0, n_part))
    c = np.array(range(0, n_cond))
    cond_vec = np.kron(np.ones((n_part,)), c)   # Condition Vector
    part_vec = np.kron(p, np.ones((n_cond,)))    # Partition vector
    return (cond_vec, part_vec)


def make_dataset(model: Model, theta: np.ndarray, cond_vec: np.ndarray,
                 n_channel: int = 30, n_sim: int = 1,
                 signal: float = 1, noise: float = 1,
                 signal_cov_channel: Optional[np.ndarray] = None,
                 noise_cov_channel: Optional[np.ndarray] = None,
                 noise_cov_trial: Optional[np.ndarray] = None,
                 use_exact_signal: bool = False,
                 use_same_signal: bool = False) -> List[Dataset]:
    """Simulates an fMRI-style data set.

    Args:
        model (Model): The model from which to generate data.
        theta (np.ndarray): Vector of parameters (one dimensional).
        cond_vec (np.ndarray): For an RSA-style model, a vector of
            experimental conditions. For an encoding-style model, a design
            matrix (n_obs x n_cond).
        n_channel (int, optional): Number of channels. Default is 30.
        n_sim (int, optional): Number of simulations with the same signal.
            Default is 1.
        signal (float, optional): Signal variance (multiplied by predicted G).
            Default is 1.
        noise (float, optional): Noise variance. Default is 1.
        signal_cov_channel (np.ndarray, optional): Covariance matrix of the
            signal across channels. Default is None.
        noise_cov_channel (np.ndarray, optional): Covariance matrix of noise.
            Default is None (identity).
        noise_cov_trial (np.ndarray, optional): Covariance matrix of noise
            across trials. Default is None.
        use_exact_signal (bool, optional): Makes the signal so that G is
            exactly as specified. Default is False.
        use_same_signal (bool, optional): Uses the same signal for all
            simulations. Default is False.

    Returns:
        List[Dataset]: List of rsatoolbox.Dataset with obs_descriptors.
    """

    # Get the model prediction and build second moment matrix
    # Note that this step assumes that RDM uses squared Euclidean distances
    RDM = model.predict(theta)
    D = squareform(RDM)
    H = rsatoolbox.util.matrix.centering(D.shape[0])
    G = -0.5 * (H @ D @ H)

    # Make design matrix
    if cond_vec.ndim == 1:
        Zcond = rsatoolbox.util.matrix.indicator(cond_vec)
    elif cond_vec.ndim == 2:
        Zcond = cond_vec
    else:
        raise ValueError("cond_vec needs to be either vector or design matrix")
    n_obs, _ = Zcond.shape

    # If signal_cov_channel is given, precalculate the cholesky decomp
    if signal_cov_channel is None:
        signal_chol_channel = None
    else:
        if signal_cov_channel.shape != (n_channel, n_channel):
            raise ValueError("Signal covariance for channels needs to be \
                              n_channel x n_channel array")
        signal_chol_channel = np.linalg.cholesky(signal_cov_channel)

    # If noise_cov_channel is given, precalculate the cholinsky decomp
    if noise_cov_channel is None:
        noise_chol_channel = None
    else:
        if noise_cov_channel.shape != (n_channel, n_channel):
            raise ValueError("noise covariance for channels needs to be \
                              n_channel x n_channel array")
        noise_chol_channel = np.linalg.cholesky(noise_cov_channel)

    # If noise_cov_trial is given, precalculate the cholinsky decomp
    if noise_cov_trial is None:
        noise_chol_trial = None
    else:
        if noise_cov_trial.shape != (n_obs, n_obs):
            raise ValueError("noise covariance for trials needs to be \
                              n_obs x n_obs array")
        noise_chol_trial = np.linalg.cholesky(noise_cov_trial)

    # Generate the signal - here same for all simulations
    if use_same_signal:
        true_U = make_signal(G, n_channel, use_exact_signal,
                             signal_chol_channel)

    # Generate noise as a matrix normal, independent across partitions
    # If noise covariance structure is given, it is assumed that it's the same
    # across different partitions
    obs_des = {"cond_vec": cond_vec}
    des = {"signal": signal, "noise": noise,
           "model": model.name, "theta": theta}
    dataset_list = []
    for n in range(0, n_sim):
        # If necessary - make a new signal
        if n==0 or not use_same_signal:
            true_U = make_signal(G, n_channel, use_exact_signal,
                                 signal_chol_channel)
        # Make noise with normal distribution
        # - allows later plugin of other dists
        epsilon = np.random.uniform(0, 1, size=(n_obs, n_channel))
        epsilon = ss.norm.ppf(epsilon) * np.sqrt(noise)
        # Now add spatial and temporal covariance structure as required
        if noise_chol_channel is not None:
            epsilon = epsilon @ noise_chol_channel
        if noise_chol_trial is not None:
            epsilon = noise_chol_trial @ epsilon
        # Assemble the data set
        data = Zcond @ true_U * np.sqrt(signal) + epsilon
        dataset = rsatoolbox.data.Dataset(data,
                                     obs_descriptors=obs_des,
                                     descriptors=des)
        dataset_list.append(dataset)
    return dataset_list


def make_signal(G: np.ndarray, n_channel: int, make_exact: bool = False,
                chol_channel: Optional[np.ndarray] = None) -> np.ndarray:
    """Generates a signal with a specified second-moment matrix (G).

    To avoid errors, if the number of channels is smaller than the number of
    patterns, a representation with the minimal number of dimensions is
    generated and dimensions are then deleted to yield the desired number of
    dimensions.

    Args:
        G (np.ndarray): Desired second moment matrix (n_cond x n_cond).
        n_channel (int): Number of channels.
        make_exact (bool, optional): Enforce exact signal distances.
            Default is False.
        chol_channel (np.ndarray, optional): Cholesky decomposition of the
            signal covariance matrix. Default is None (makes the signal i.i.d.).

    Returns:
        np.ndarray: (n_cond x n_channel) random signal.
    """
    # Generate the true patterns with exactly correct second moment matrix
    n_cond = G.shape[0]
    if n_cond > n_channel:
        n_channel_final = n_channel
        n_channel = n_cond
    else:
        n_channel_final = None
    # We use two-step procedure allow for different distributions later on
    true_U = np.random.uniform(0, 1, size=(n_cond, n_channel))
    true_U = ss.norm.ppf(true_U)
    true_U = true_U - np.mean(true_U, axis=1, keepdims=True)
    # Make orthonormal row vectors
    if make_exact:
        E = true_U @ true_U.transpose()
        L_E, D_E, _ = sl.ldl(E)
        D_E[D_E < 1e-15] = 1e-15  # we need an invertible solution!
        D_E = np.sqrt(D_E)
        E_chol = L_E @ D_E
        true_U = np.linalg.solve(E_chol, true_U) * np.sqrt(n_channel)
    # Impose spatial covariance matrix
    if chol_channel is not None:
        true_U = true_U @ chol_channel
    # Now produce data with the known second-moment matrix
    # Use positive eigenvectors only
    # (cholesky does not work with rank-deficient matrices)
    L, D, _ = sl.ldl(G)
    D[D < 1e-15] = 0
    D = np.sqrt(D)
    chol_G = L @ D
    true_U = (chol_G @ true_U)
    if n_channel_final:
        true_U = true_U[:, :n_channel_final]
    return true_U
