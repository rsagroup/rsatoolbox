#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Definition of RSA Model class and subclasses."""

from __future__ import annotations
from typing import Dict, Optional, Union
import numpy as np
from rsatoolbox.rdm import RDMs
from rsatoolbox.rdm import rdms_from_dict
from rsatoolbox.util.rdm_utils import batch_to_vectors
from .fitter import fit_mock, fit_optimize, fit_select, fit_interpolate


class Model:
    """Abstract model class.

    Defines members that every class needs to have, but does not implement any
    interesting behavior. Inherit from this class to define specific model
    types.

    Args:
        name (str): the model name.

    Attributes:
        name (str): the model name.
        n_param (int): number of parameters.
        default_fitter (Callable): the default fitting function.
        rdm_obj (Optional[RDMs]): the RDMs defining the model.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.n_param = 0
        self.default_fitter = fit_mock
        self.rdm_obj = None

    def predict(self, theta: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns the predicted rdm vector.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None.

        Returns:
            np.ndarray: rdm vector.

        Raises:
            NotImplementedError: always, as this is the abstract class.
        """
        raise NotImplementedError(
            "Predict function not implemented in used model class!")

    def predict_rdm(self, theta: Optional[np.ndarray] = None) -> RDMs:
        """Returns the predicted rdm as an object.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None.

        Returns:
            RDMs: rdm object.

        Raises:
            NotImplementedError: always, as this is the abstract class.
        """
        raise NotImplementedError(
            "Predict rdm function not implemented in used model class!")

    def fit(self, data: RDMs, method: str = 'cosine',
            pattern_idx: Optional[np.ndarray] = None,
            pattern_descriptor: Optional[str] = None,
            sigma_k: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit the model to a RDM object data.

        Args:
            data (RDMs): the RDMs to be fit with the model.
            method (str, optional): how to measure rdm_similarity.
                Default is 'cosine'.
            pattern_idx (np.ndarray, optional): which patterns to use.
                Default is None, which uses all patterns.
            pattern_descriptor (str, optional): which part of the dict to use
                to interpret pattern_idx. Default is None.
            sigma_k (np.ndarray, optional): pattern-covariance matrix used
                only for whitened distances (ending in _cov) to compute the
                covariance matrix for rdms. Default is None.

        Returns:
            np.ndarray: parameter vector (one dimensional).
        """
        return self.default_fitter(self, data, method=method,
                                   pattern_idx=pattern_idx,
                                   pattern_descriptor=pattern_descriptor,
                                   sigma_k=sigma_k)

    def to_dict(self) -> Dict:
        """Converts the model into a dictionary, which can be used for saving.

        Returns:
            Dict: A dictionary containing all data needed to recreate the
            object.
        """
        model_dict = {}
        if self.rdm_obj:
            model_dict['rdm'] = self.rdm_obj.to_dict()
        else:
            model_dict['rdm'] = None
        model_dict['name'] = self.name
        model_dict['type'] = type(self).__name__
        return model_dict


class ModelFixed(Model):
    """Fixed model.

    This is a parameter-free model that simply predicts a fixed RDM.
    It takes an rdm object, a vector or a matrix as input to define the RDM.

    Args:
        name (str): Model name.
        rdm (Union[RDMs, np.ndarray]): rdms in one object, a vector or a
            matrix.

    Attributes:
        rdm (np.ndarray): the predicted rdm vector.
        n_cond (int): number of conditions.

    Raises:
        NameError: when an rdm vector of invalid length is given.
    """

    def __init__(self, name: str, rdm: Union[RDMs, np.ndarray]) -> None:
        Model.__init__(self, name)
        if isinstance(rdm, RDMs):
            self.rdm_obj = rdm
            self.rdm = np.mean(rdm.get_vectors(), axis=0)
            self.n_cond = rdm.n_cond
        elif rdm.ndim == 1:  # User passed a vector
            self.rdm_obj = RDMs(np.array([rdm]))
            self.n_cond = (1 + np.sqrt(1 + 8 * rdm.size)) / 2
            if self.n_cond % 1 != 0:
                raise NameError(
                    "RDM vector needs to have size of ncond*(ncond-1)/2")
            self.rdm = rdm
        else:  # User passed a matrix
            self.rdm_obj = RDMs(np.array([rdm]))
            self.rdm, _, self.n_cond = batch_to_vectors(np.array([rdm]))
            self.rdm = self.rdm[0]
        self.n_param = 0
        self.default_fitter = fit_mock
        self.rdm_obj.pattern_descriptors['index'] = np.arange(self.n_cond)

    def predict(self, theta: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns the predicted rdm vector.

        For the fixed model there are no parameters. theta is ignored.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None.

        Returns:
            np.ndarray: rdm vector.
        """
        return self.rdm

    def predict_rdm(self, theta: Optional[np.ndarray] = None) -> RDMs:
        """Returns the predicted rdm as an object.

        For the fixed model there are no parameters. theta is ignored.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None.

        Returns:
            RDMs: rdm object.
        """
        return self.rdm_obj


class ModelSelect(Model):
    """Selection model.

    This model has a set of RDMs and selects one of them as its prediction.
    theta should here be an integer index.

    Args:
        name (str): Model name.
        rdm (Union[RDMs, np.ndarray]): rdms in one object, as vectors or as
            matrices.

    Attributes:
        rdm (np.ndarray): the rdm vectors to select from.
        n_cond (int): number of conditions.
        n_rdm (int): number of rdms.

    Raises:
        NameError: when rdm vectors of invalid length are given.
    """

    # Model Constructor
    def __init__(self, name: str, rdm: Union[RDMs, np.ndarray]) -> None:
        Model.__init__(self, name)
        if isinstance(rdm, RDMs):
            self.rdm_obj = rdm
            self.rdm = rdm.get_vectors()
            self.n_cond = rdm.n_cond
        elif rdm.ndim == 2:  # User supplied vectors
            self.rdm_obj = RDMs(rdm)
            self.n_cond = (1 + np.sqrt(1 + 8 * rdm.shape[1])) / 2
            if self.n_cond % 1 != 0:
                raise NameError(
                    "RDM vector needs to have size of ncond*(ncond-1)/2")
            self.rdm = rdm
        else:  # User passed matrixes
            self.rdm_obj = RDMs(rdm)
            self.rdm, _, self.n_cond = batch_to_vectors(rdm)
        self.n_param = 1
        self.n_rdm = self.rdm_obj.n_rdm
        self.default_fitter = fit_select

    def predict(self, theta: int = 0) -> np.ndarray:
        """Returns the predicted rdm vector.

        Args:
            theta (int, optional): index of the rdm to select. Default is 0.

        Returns:
            np.ndarray: rdm vector.
        """
        return self.rdm[theta]

    def predict_rdm(self, theta: int = 0) -> RDMs:
        """Returns the predicted rdm as an object.

        Args:
            theta (int, optional): index of the rdm to select. Default is 0.

        Returns:
            RDMs: rdm object.
        """
        return self.rdm_obj[theta]


class ModelWeighted(Model):
    """Weighted model.

    Models the RDM as a weighted sum of a set of RDMs.

    Args:
        name (str): Model name.
        rdm (Union[RDMs, np.ndarray]): rdms in one object, as vectors or as
            matrices.

    Attributes:
        rdm (np.ndarray): the rdm vectors to combine.
        n_cond (int): number of conditions.
        n_rdm (int): number of rdms.

    Raises:
        NameError: when rdm vectors of invalid length are given.
    """

    # Model Constructor
    def __init__(self, name: str, rdm: Union[RDMs, np.ndarray]) -> None:
        Model.__init__(self, name)
        if isinstance(rdm, RDMs):
            self.rdm_obj = rdm
            self.rdm = rdm.get_vectors()
            self.n_cond = rdm.n_cond
        elif rdm.ndim == 2:  # User supplied vectors
            self.rdm_obj = RDMs(rdm)
            self.n_cond = (1 + np.sqrt(1 + 8 * rdm.shape[1])) / 2
            if self.n_cond % 1 != 0:
                raise NameError(
                    "RDM vector needs to have size of ncond*(ncond-1)/2")
            self.rdm = rdm
        else:  # User passed matrixes
            self.rdm_obj = RDMs(rdm)
            self.rdm, _, self.n_cond = batch_to_vectors(rdm)
        self.n_param = self.rdm_obj.n_rdm
        self.n_rdm = self.rdm_obj.n_rdm
        self.default_fitter = fit_optimize

    def predict(self, theta: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns the predicted rdm vector.

        theta are the weights for the different rdms.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None, which weights all rdms
                with 1.

        Returns:
            np.ndarray: rdm vector.
        """
        if theta is None:
            theta = np.ones(self.n_rdm)
        theta = np.array(theta)
        return np.matmul(self.rdm.T, theta.reshape(-1))

    def predict_rdm(self, theta: Optional[np.ndarray] = None) -> RDMs:
        """Returns the predicted rdm as an object.

        theta are the weights for the different rdms.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None, which weights all rdms
                with 1.

        Returns:
            RDMs: rdm object.
        """
        if theta is None:
            theta = np.ones(self.n_rdm)
        theta = np.array(theta)
        dissimilarities = np.matmul(self.rdm.T, theta.reshape(-1))
        rdms = RDMs(
            dissimilarities.reshape(1, -1),
            dissimilarity_measure=self.rdm_obj.dissimilarity_measure,
            descriptors=self.rdm_obj.descriptors,
            pattern_descriptors=self.rdm_obj.pattern_descriptors)
        return rdms


class ModelInterpolate(Model):
    """Interpolation model.

    Models the RDM as an interpolation between 2 neighboring rdms.

    Args:
        name (str): Model name.
        rdm (Union[RDMs, np.ndarray]): rdms in one object, as vectors or as
            matrices.

    Attributes:
        rdm (np.ndarray): the rdm vectors to interpolate between.
        n_cond (int): number of conditions.
        n_rdm (int): number of rdms.

    Raises:
        NameError: when rdm vectors of invalid length are given.
    """

    # Model Constructor
    def __init__(self, name: str, rdm: Union[RDMs, np.ndarray]) -> None:
        Model.__init__(self, name)
        if isinstance(rdm, RDMs):
            self.rdm_obj = rdm
            self.rdm = rdm.get_vectors()
            self.n_cond = rdm.n_cond
        elif rdm.ndim == 2:  # User supplied vectors
            self.rdm_obj = RDMs(rdm)
            self.n_cond = (1 + np.sqrt(1 + 8 * rdm.shape[1])) / 2
            if self.n_cond % 1 != 0:
                raise NameError(
                    "RDM vector needs to have size of ncond*(ncond-1)/2")
            self.rdm = rdm
        else:  # User passed matrixes
            self.rdm_obj = RDMs(rdm)
            self.rdm, _, self.n_cond = batch_to_vectors(rdm)
        self.n_param = self.rdm_obj.n_rdm
        self.n_rdm = self.rdm_obj.n_rdm
        self.default_fitter = fit_interpolate

    def predict(self, theta: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns the predicted rdm vector.

        theta are the weights for the different rdms.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None, which weights the first
                two rdms with 0.5.

        Returns:
            np.ndarray: rdm vector.
        """
        if theta is None:
            theta = np.zeros(self.n_rdm)
            theta[0] = 0.5
            theta[1] = 0.5
        theta = np.array(theta)
        return np.matmul(self.rdm.T, theta.reshape(-1))

    def predict_rdm(self, theta: Optional[np.ndarray] = None) -> RDMs:
        """Returns the predicted rdm as an object.

        theta are the weights for the different rdms; negative weights are
        set to 0.

        Args:
            theta (np.ndarray, optional): the model parameter vector
                (one dimensional). Default is None, which weights all rdms
                with 1.

        Returns:
            RDMs: rdm object.
        """
        if theta is None:
            theta = np.ones(self.n_rdm)
        theta = np.maximum(theta, 0)
        theta = np.array(theta)
        dissimilarities = np.matmul(self.rdm.T, theta.reshape(-1))
        rdms = RDMs(
            dissimilarities.reshape(1, -1),
            dissimilarity_measure=self.rdm_obj.dissimilarity_measure,
            descriptors=self.rdm_obj.descriptors,
            pattern_descriptors=self.rdm_obj.pattern_descriptors)
        return rdms


def model_from_dict(model_dict: Dict) -> Model:
    """Recreates a model object from a dictionary.

    Args:
        model_dict (Dict): The dictionary to be turned into a model.

    Returns:
        Model: The recreated model.
    """
    if model_dict['rdm']:
        rdm_obj = rdms_from_dict(model_dict['rdm'])
    if model_dict['type'] == 'Model':
        model = Model(model_dict['name'])
    elif model_dict['type'] == 'ModelFixed':
        model = ModelFixed(model_dict['name'], rdm_obj)
    elif model_dict['type'] == 'ModelSelect':
        model = ModelSelect(model_dict['name'], rdm_obj)
    elif model_dict['type'] == 'ModelWeighted':
        model = ModelWeighted(model_dict['name'], rdm_obj)
    elif model_dict['type'] == 'ModelInterpolate':
        model = ModelInterpolate(model_dict['name'], rdm_obj)
    return model
