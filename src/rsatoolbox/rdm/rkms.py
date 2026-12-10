"""Representational kernel matrices (RKMs)

A kernel matrix holds the inner products between the condition patterns.
Unlike in an RDM, its diagonal carries information: the squared norms of the
patterns. RKMs stores each kernel matrix as its upper triangle, including the
diagonal.
"""
from __future__ import annotations
from typing import IO, TYPE_CHECKING
from copy import deepcopy
import numpy as np
from rsatoolbox.util.descriptor_utils import dict_to_list
from rsatoolbox.io.hdf5 import read_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl
from rsatoolbox.rdm.rms import RMs
if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from rsatoolbox.rdm.rdms import RDMs



class RKMs(RMs):
    """Representational kernel matrices

    Args:
        values (numpy.ndarray): the kernel matrices, as a 2d array (n_rkm x
            the upper triangle including the diagonal), a 1d array for a
            single kernel matrix, or a 3d array (n_rkm x n_cond x n_cond), of
            which the upper triangle is used
        kernel_measure (str): a description of the kernel measure, e.g.
            'inner product'
        descriptors (dict): descriptors with 1 value per RKMs object
        rkm_descriptors (dict): descriptors with 1 value per kernel matrix
        pattern_descriptors (dict): descriptors with 1 value per pattern

    Attributes:
        n_rkm (int): number of kernel matrices
        n_cond (int): number of patterns
    """

    _values_name = "values"
    _n_mat_name = "n_rkm"
    _mat_descriptors_name = "rkm_descriptors"
    _measure_name = "kernel_measure"
    _mat_label = "kernel matrices"

    @property
    def includes_diagonal(self) -> bool:
        """Kernel matrices store the upper triangle with the diagonal: the squared norms"""
        return True

    def __init__(
        self,
        values: ArrayLike,
        kernel_measure: str | None = None,
        descriptors: dict | None = None,
        rkm_descriptors: dict | None = None,
        pattern_descriptors: dict | None = None,
    ):
        super().__init__(
            values,
            kernel_measure,
            descriptors,
            rkm_descriptors,
            pattern_descriptors,
        )

    @property
    def n_rkm(self) -> int:
        """The number of kernel matrices (n_mat)"""
        return self.n_mat

    @n_rkm.setter
    def n_rkm(self, value: int) -> None:
        self.n_mat = value

    @property
    def rkm_descriptors(self) -> dict:
        """Descriptors with 1 value per kernel matrix (the mat_descriptors)"""
        return self.mat_descriptors

    @rkm_descriptors.setter
    def rkm_descriptors(self, value: dict) -> None:
        self.mat_descriptors = value

    @property
    def kernel_measure(self) -> str | None:
        """A description of the kernel measure (the measure)"""
        return self.measure

    @kernel_measure.setter
    def kernel_measure(self, value: str | None) -> None:
        self.measure = value

    def to_rdms(self) -> RDMs:
        """The squared distances between the patterns, as RDMs

        The distances are those of the space the inner products were taken in:
        squared Euclidean distances for kernels of the patterns themselves
        (calc_rkm), and the original distances for kernels made from RDMs
        (RDMs.to_rkms).

        The RDMs are labelled with the dissimilarity measure the kernels were
        made from, if they were made with RDMs.to_rkms, and as 'squared
        euclidean' otherwise. The distances are on the scale of the kernel:
        for calc_rkm's inner products they are not divided by the number of
        channels, unlike calc_rdm's 'euclidean' distances.

        Returns:
            RDMs: one RDM per kernel matrix
        """
        from rsatoolbox.rdm.rdms import RDMs
        matrices = self.get_matrices()
        norms = np.diagonal(matrices, axis1=1, axis2=2)
        distances = norms[:, :, None] + norms[:, None, :] - 2 * matrices
        descriptors = deepcopy(self.descriptors)
        measure = descriptors.pop('dissimilarity_measure', 'squared euclidean')
        return RDMs(
            dissimilarities=distances,
            dissimilarity_measure=measure,
            descriptors=descriptors,
            rdm_descriptors=deepcopy(self.rkm_descriptors),
            pattern_descriptors=deepcopy(self.pattern_descriptors),
        )



def rkms_from_dict(rkm_dict: dict) -> RKMs:
    """creates an RKMs object from a dictionary

    Args:
        rkm_dict(dict): dictionary with information

    Returns:
        rkms(RKMs): the regenerated RKMs object
    """
    return RKMs(
        values=rkm_dict["values"],
        descriptors=rkm_dict["descriptors"],
        rkm_descriptors=dict_to_list(rkm_dict["rkm_descriptors"]),
        pattern_descriptors=dict_to_list(rkm_dict["pattern_descriptors"]),
        kernel_measure=rkm_dict["kernel_measure"],
    )


def load_rkm(filename: str | IO, file_type: str | None = None) -> RKMs:
    """loads an RKMs object from disk

    Args:
        filename(String): path to file to load or open file
        file_type(String): Type of file to load:
            "hdf5": hdf5 file
            "pkl": pickle file
            the file type is optional for filenames,
            for which the type is inferred from the file extension
    """
    if file_type is None and isinstance(filename, str):
        if filename[-4:] == ".pkl":
            file_type = "pkl"
        elif filename[-3:] == ".h5" or filename[-4:] == "hdf5":
            file_type = "hdf5"
    if file_type == "hdf5":
        rkm_dict = read_dict_hdf5(filename)
    elif file_type == "pkl":
        rkm_dict = read_dict_pkl(filename)
    else:
        raise ValueError("filetype not understood")
    return rkms_from_dict(rkm_dict)
