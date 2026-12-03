#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Definition of RSA Model family
"""
from __future__ import annotations
from typing import TYPE_CHECKING, List, Tuple
import itertools
import numpy as np
from rsatoolbox.rdm import RDMs
from .model import ModelWeighted

if TYPE_CHECKING:
    from .model import Model


class ModelFamily():
    """Collection of fixed models and the families of combinations they form.

    Args:
        models (list): List of fixed models used to build the family.

    Attributes:
        num_models (int): Total number of fixed models.
        num_family_members (int): Total number of possible combinations of
            fixed models, 2**num_models.
        family_list (list): List of selected fixed model indices for all
            family members.
        model_indices (np.ndarray): Binary array indicating the selected fixed
            models for each family member.
        __create_model_family (method): Generates family_list and model_indices.
        models (list): The fixed models used to build the family.

    """

    num_models: int
    num_family_members: int
    family_list: List[Tuple[int, ...]]
    model_indices: np.ndarray
    models: List[Model]

    def __init__(self, models: List[Model]) -> None:
        """Initialize the model family.

        Args:
            models (list): List of fixed models.

        """
        self.num_models = len(models)
        self.models = models
        self.num_family_members = 2**self.num_models-1
        self.family_list, self.model_indices = self.__create_model_family()

    def __create_model_family(self) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
        """Create the model family list and the indices of its members.

        Returns:
            tuple: (family_list, model_indices)
                family_list (list): List of selected fixed model indices for
                    all family members.
                model_indices (np.ndarray): Binary array indicating the
                    selected fixed models for each family member.
        """
        family_list = []
        indices = np.zeros((self.num_family_members, self.num_models))
        models_index_array = range(self.num_models)
        count = 0
        for subset_length in range(1, self.num_models+1):
            for subset in itertools.combinations(models_index_array, subset_length):
                selected_indices = [models_index_array.index(x) for x in subset]
                indices[count, selected_indices] = 1
                family_list.append(subset)
                count += 1
        return family_list, indices

    def get_family_member(self, family_index: int) -> List[Model]:
        """Return the family member corresponding to an input index.

        Args:
            family_index (int): Index corresponding to a family member.

        Returns:
            list: The family member (a list of models) corresponding to the
                input index.
        """

        member_indices = list(self.family_list[family_index])
        family_member = [self.models[i] for i in member_indices]

        return family_member

    def get_all_family_members(self) -> List[ModelWeighted]:
        """Return a list of all weighted family members.

        Returns:
            list: List of weighted models, one per family member.
        """
        all_family_members = []
        for family_index in range(self.num_family_members):
            family_member = self.get_family_member(family_index)
            member_rdms = []
            member_name = ""
            for model in family_member:
                member_rdms.append(model.predict_rdm().get_vectors().ravel())
                member_name = member_name + "_" + model.name
            member_rdms = np.array(member_rdms)
            member_rdms = RDMs(member_rdms)

            weighted_model = ModelWeighted(member_name, member_rdms)
            all_family_members.append(weighted_model)

        return all_family_members
