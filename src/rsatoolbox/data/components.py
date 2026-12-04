#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Computes and projects data onto a subspace defined by a set of components.

RDMs can then be visualized in that subspace.

See demo_component_projection.ipynb

@author: snormanhaignere
"""

from __future__ import annotations
import numpy as np
import sklearn.decomposition
from typing import List, Optional, Union
from numpy.typing import NDArray
from .dataset import Dataset, DatasetBase


class Components:
    """Component model of data matrix D ~ R * W.

    Contains functions for computing component decompositions and for
    reconstructing data given those component decompositions.

    Attributes:
        R (Optional[np.ndarray]): [stimuli x component] response matrix.
        W (Optional[np.ndarray]): [component x channel] weight matrix.
        n_components (Optional[int]): number of components.
        descriptors (Optional[dict]): dataset descriptors of the decomposed data.
        obs_descriptors (Optional[dict]): observation descriptors of the
            decomposed data.
        channel_descriptors (Optional[dict]): channel descriptors of the
            decomposed data.
    """

    def __init__(self, R: Optional[np.ndarray] = None, W: Optional[np.ndarray] = None) -> None:
        """Constructs the core component object.

        When called with no arguments, R and W are simply set to None.
        Once initialized, you can compute components from data using one of
        the component functions: pca, fastica.

        Args:
            R (np.ndarray, optional): [stimuli x component] response matrix.
                Default is None.
            W (np.ndarray, optional): [component x channel] weight matrix.
                Default is None.

        Raises:
            NameError: when the columns of R do not match the rows of W.
        """

        self.R = R
        self.W = W
        self.descriptors = None
        self.obs_descriptors = None
        self.channel_descriptors = None

        if (self.R is not None) and (self.W is not None):
            if self.R.shape[1] != self.W.shape[0]:
                raise NameError('Columns of R must match rows of W')
            self.n_components = self.R.shape[1]
        else:
            self.n_components = None

    def reconstruct(self, subset: Optional[List[int]] = None) -> np.ndarray:
        """Reconstructs data by multiplying response and weight matrices.

        Args:
            subset (List[int], optional): list of component indices.
                Default is None, which uses all components.

        Returns:
            np.ndarray: [stimuli x channel] reconstruction of the data.

        Raises:
            ValueError: when the decomposition has not been computed yet.
        """
        if self.R is None or self.W is None:
            raise ValueError("Decomposition not yet computed, cannot reconstruct")
        if subset is not None:
            measurements = np.matmul(self.R[:, subset], self.W[subset, :])
        else:
            measurements = np.matmul(self.R, self.W)
        return measurements

    def reconstruct_dataset(self, subset: Optional[List[int]] = None) -> Dataset:
        """Reconstructs a dataset by multiplying response and weight matrices.

        Args:
            subset (List[int], optional): list of component indices.
                Default is None, which uses all components.

        Returns:
            Dataset: dataset object with the reconstructed data.
        """
        return Dataset(
            self.reconstruct(subset=subset),
            descriptors=self.descriptors,
            obs_descriptors=self.obs_descriptors,
            channel_descriptors=self.channel_descriptors)

    def pca(self, measurements: Union[np.ndarray, DatasetBase],
            n_components: Optional[int] = None) -> None:
        """PCA decomposition of data matrix.

        Decomposition is computed using SVD:
            D = USV

        Components are then given by:
            R = U
            W = SV

        The results are stored in self.R and self.W.

        Args:
            measurements (Union[np.ndarray, DatasetBase]): [stimuli x channel]
                data matrix or dataset.
            n_components (int, optional): if specified, only keeps the top
                N PCs: R = R[:, :n_components], W = W[:n_components, :].
                Default is None, which keeps all components.
        """
        if isinstance(measurements, DatasetBase):
            self.descriptors = measurements.descriptors
            self.obs_descriptors = measurements.obs_descriptors
            self.channel_descriptors = measurements.channel_descriptors
            measurements = measurements.measurements
        [U, s, Vh] = np.linalg.svd(measurements, full_matrices=False)
        self.R = U
        self.W = np.expand_dims(s, axis=1) * Vh
        self._select_top_components(n_components)

    def fastica(self, measurements: Union[np.ndarray, DatasetBase],
                n_components: Optional[int] = None,
                method_params: Optional[dict] = None) -> None:
        """Decomposition computed using FastICA.

        Returns decomposition with maximally independent weights,
        as estimated using FastICA. Unlike PCA, component responses
        can be correlated. In the language of ICA, R is the 'mixing matrix'.

        Note that unlike standard ICA, the weights returned are not
        zero-mean. The weights returned are given by the product of the
        response profile matrix (mixing matrix) with the data matrix,
        which provides a way to infer a meaningful mean.

        Data can be first projected onto a low-dimensional subspace
        using PCA, which is often a good idea (see n_components argument)

        Decomposition performed using sklearn:
            sklearn.decomposition.FastICA
            https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html
            https://scikit-learn.org/stable/auto_examples/decomposition/plot_ica_blind_source_separation.html

        The results are stored in self.R and self.W.

        Args:
            measurements (Union[np.ndarray, DatasetBase]): [stimuli x channel]
                data matrix or dataset.
            n_components (int, optional): if specified, data is first
                reduced in dimensionality using PCA, and then rotated
                to maximize independence within this subspace.
                Default is None.
            method_params (dict, optional): additional parameters to pass to
                the sklearn function, see
                https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html
                Default is None.
        """
        if isinstance(measurements, DatasetBase):
            self.descriptors = measurements.descriptors
            self.obs_descriptors = measurements.obs_descriptors
            self.channel_descriptors = measurements.channel_descriptors
            measurements = measurements.measurements

        if method_params is None:
            method_params = {}
        ica = sklearn.decomposition.FastICA(
            n_components=n_components, **method_params)
        ica.fit_transform(np.transpose(measurements))
        self.R = ica.mixing_
        self.W = np.matmul(np.linalg.pinv(self.R), measurements)

    def _select_top_components(self, n_components: Optional[int] = None) -> None:
        """Keeps only the first n_components components."""
        if self.R is None or self.W is None:
            return
        if n_components is not None:
            self.R = self.R[:, :n_components]
            self.W = self.W[:n_components, :]
            self.n_components = n_components

    def order_components(self, order: List[int]) -> None:
        """Re-orders the components.

        Args:
            order (List[int]): new order of the component indices.
        """
        if self.R is not None:
            self.R = self.R[:, order]
        if self.W is not None:
            self.W = self.W[order, :]
