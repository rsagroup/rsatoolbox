"""Representational dissimilarity matrices (RDMs)

An RDM holds the dissimilarities between condition patterns. RDMs stores each
RDM as its upper triangle, without the diagonal, which is zero. The module
also has functions to load (load_rdm), merge (concat), permute (permute_rdms)
and build (get_categorical_rdm) RDMs.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, overload, IO
import warnings
from copy import deepcopy
from collections.abc import Iterable, Sequence
import numpy as np
from rsatoolbox.io.pandas import rdms_to_df
from rsatoolbox.util.descriptor_utils import dict_to_list
from rsatoolbox.util.data_utils import extract_dict
from rsatoolbox.rdm.combine import _merged_rdm_descriptors
from rsatoolbox.io.hdf5 import read_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl
from rsatoolbox.rdm.rms import RMs
if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray
    from pandas import DataFrame

    from rsatoolbox.rdm.rkms import RKMs

# the dissimilarity measures that are squared distances, from which kernel
# matrices can be computed (RDMs.to_rkms)
_SQUARED_DISTANCES = ('squared euclidean', 'squared mahalanobis', 'crossnobis')


class RDMs(RMs):
    """RDMs class

    Args:
        dissimilarities (numpy.ndarray):
            either a 2d np-array (n_rdm x vectorform of dissimilarities)
            or a 3d np-array (n_rdm x n_cond x n_cond)
        dissimilarity_measure (String):
            a description of the dissimilarity measure (e.g. 'Euclidean')
        descriptors (dict):
            descriptors with 1 value per RDMs object
        rdm_descriptors (dict):
            descriptors with 1 value per RDM
        pattern_descriptors (dict):
            descriptors with 1 value per RDM column

    Attributes:
        n_rdm(int): number of rdms
        n_cond(int): number of patterns

    """

    _values_name = "dissimilarities"
    _n_mat_name = "n_rdm"
    _mat_descriptors_name = "rdm_descriptors"
    _measure_name = "dissimilarity_measure"
    _mat_label = "RDM(s)"

    @property
    def includes_diagonal(self) -> bool:
        """RDMs store the upper triangle without the diagonal, which is zero"""
        return False

    def __init__(
        self,
        dissimilarities: ArrayLike,
        dissimilarity_measure: str | None = None,
        descriptors: dict | None = None,
        rdm_descriptors: dict | None = None,
        pattern_descriptors: dict | None = None,
    ):
        super().__init__(
            dissimilarities,
            dissimilarity_measure,
            descriptors,
            rdm_descriptors,
            pattern_descriptors,
        )

    @property
    def dissimilarities(self) -> NDArray:
        """The RDMs as vectors, one row per RDM (the values)"""
        return self.values

    @dissimilarities.setter
    def dissimilarities(self, value: NDArray) -> None:
        self.values = value

    @property
    def n_rdm(self) -> int:
        """The number of RDMs (n_mat)"""
        return self.n_mat

    @n_rdm.setter
    def n_rdm(self, value: int) -> None:
        self.n_mat = value

    @property
    def rdm_descriptors(self) -> dict:
        """Descriptors with 1 value per RDM (the mat_descriptors)"""
        return self.mat_descriptors

    @rdm_descriptors.setter
    def rdm_descriptors(self, value: dict) -> None:
        self.mat_descriptors = value

    @property
    def dissimilarity_measure(self) -> str | None:
        """A description of the dissimilarity measure (the measure)"""
        return self.measure

    @dissimilarity_measure.setter
    def dissimilarity_measure(self, value: str | None) -> None:
        self.measure = value

    def get_framing_mask(self) -> NDArray:
        """Mask of the distances that involve a frame pattern

        For RDMs computed from framed data (see Dataset.frame), returns an
        n_cond x n_cond matrix with 1 in the rows and columns of the frame
        patterns (all-zero and all-c) and 0 elsewhere. Pass it to
        get_v(rdm_mask=...) to keep the signal-dependent part of V only for
        these distances, as in the framed RSA preprint (Methods, p. 15).

        Returns:
            ndarray: n_cond x n_cond mask

        Raises:
            ValueError: if the RDMs have no 'framing' pattern descriptor
        """
        if 'framing' not in self.pattern_descriptors:
            raise ValueError(
                "These RDMs have no 'framing' pattern descriptor. Compute them from a "
                "framed dataset (Dataset.frame).")
        is_frame = np.asarray(self.pattern_descriptors['framing']) != 'original'
        return (is_frame[:, None] | is_frame[None, :]).astype(float)

    def to_df(self) -> DataFrame:
        """Return a new long-form pandas DataFrame representing this RDM

        See `rsatoolbox.io.pandas.rdms_to_df` for details

        Returns:
            pandas.DataFrame: The DataFrame for this RDMs object
        """
        return rdms_to_df(self)

    def to_rkms(self) -> RKMs:
        """The kernel matrices of framed RDMs of squared distances

        For RDMs computed from data framed with the all-zero pattern (see
        Dataset.frame), the inner products between the patterns follow from
        their squared distances to the all-zero pattern:
        k_ij = (d_i0 + d_j0 - d_ij) / 2. The kernel matrices are on the scale
        of the distances: calc_rdm's 'euclidean' divides by the number of
        channels, so these inner products are divided by it too.

        The dissimilarity measure is kept in the descriptors, so that
        RKMs.to_rdms labels the distances it gives back with it.

        Returns:
            RKMs: one kernel matrix per RDM, over all patterns except the
                all-zero pattern

        Raises:
            ValueError: if the RDMs aren't squared distances, or don't have
                exactly one all-zero frame pattern
        """
        from rsatoolbox.rdm.rkms import RKMs
        if self.dissimilarity_measure not in _SQUARED_DISTANCES:
            raise ValueError(
                f"Kernel matrices follow from squared distances {_SQUARED_DISTANCES}, "
                f"not from '{self.dissimilarity_measure}'")
        if 'framing' not in self.pattern_descriptors:
            raise ValueError(
                "These RDMs have no 'framing' pattern descriptor. Compute them from a "
                "dataset framed with the all-zero pattern (Dataset.frame).")
        is_zero = np.asarray(self.pattern_descriptors['framing']) == 'all_z'
        if np.sum(is_zero) != 1:
            raise ValueError(
                f"Kernel matrices need exactly one all-zero pattern, these RDMs have "
                f"{np.sum(is_zero)}")
        distances = self.get_matrices()
        to_zero = distances[:, is_zero.nonzero()[0][0], :]
        kernels = (to_zero[:, :, None] + to_zero[:, None, :] - distances) / 2
        keep = (~is_zero).nonzero()[0]
        descriptors = deepcopy(self.descriptors)
        descriptors['dissimilarity_measure'] = self.dissimilarity_measure
        return RKMs(
            values=kernels[(slice(None),) + np.ix_(keep, keep)],
            kernel_measure='inner product',
            descriptors=descriptors,
            rkm_descriptors=deepcopy(self.rdm_descriptors),
            pattern_descriptors=extract_dict(deepcopy(self.pattern_descriptors), keep),
        )



def rdms_from_dict(rdm_dict: dict) -> RDMs:
    """creates a RDMs object from a dictionary

    Args:
        rdm_dict(dict): dictionary with information

    Returns:
        rdms(RDMs): the regenerated RDMs object

    """
    rdms = RDMs(
        dissimilarities=rdm_dict["dissimilarities"],
        descriptors=rdm_dict["descriptors"],
        rdm_descriptors=dict_to_list(rdm_dict["rdm_descriptors"]),
        pattern_descriptors=dict_to_list(rdm_dict["pattern_descriptors"]),
        dissimilarity_measure=rdm_dict["dissimilarity_measure"],
    )
    return rdms


def load_rdm(filename: str | IO, file_type: str | None = None) -> RDMs:
    """loads a RDMs object from disk

    Args:
        filename(String): path to file to load or open file
        file_type(String): Type of file to load:
            "hdf5": hdf5 file
            "pkl": pickle file
            the file type is optional for filenames,
            for which the type is inferred from the file extension

    """
    if file_type is None:
        if isinstance(filename, str):
            if filename[-4:] == ".pkl":
                file_type = "pkl"
            elif filename[-3:] == ".h5" or filename[-4:] == "hdf5":
                file_type = "hdf5"
    if file_type == "hdf5":
        rdm_dict = read_dict_hdf5(filename)
    elif file_type == "pkl":
        rdm_dict = read_dict_pkl(filename)
    else:
        raise ValueError("filetype not understood")
    return rdms_from_dict(rdm_dict)


@overload
def concat(*rdms: list[RDMs], target_pdesc: str | None = None) -> RDMs:
    """Concatenates a list of RDMs objects: concat([rdms1, rdms2])"""
    ...


@overload
def concat(*rdms: RDMs, target_pdesc: str | None = None) -> RDMs:
    """Concatenates RDMs objects passed as separate arguments: concat(rdms1, rdms2)"""
    ...


def concat(*rdms, target_pdesc: str | None = None) -> RDMs:
    """Merge into single RDMs object
    requires that the rdms have the same shape
    descriptor and pattern descriptors are taken from the first rdms object
    for rdm_descriptors concatenation is tried
    the rdm index is reinitialized

    Args:
        rdms(iterable of rsatoolbox.rdm.RDMs): RDMs objects to be concatenated
            or multiple RDMs as separate arguments
        target_pdesc(optional, str): a pattern descriptor to use for sorting

    Returns:
        rsatoolbox.rdm.RDMs: concatenated rdms object

    """
    if len(rdms) == 1:  # single argument
        if isinstance(rdms[0], RDMs):
            rdms_list = [rdms[0]]
        else:
            rdms_list = list(rdms[0])
    else:  # multiple arguments
        rdms_list = list(rdms)
    assert isinstance(
        rdms_list[0], RDMs
    ), "Supply list of RDMs objects, or RDMs objects as separate arguments"

    descriptors, rdm_descriptors = _merged_rdm_descriptors(rdms_list)

    if target_pdesc is None:
        # see if we can find an authoritative descriptor for pattern order
        pdescs = rdms_list[0].pattern_descriptors.keys()
        pdesc_candidates = list(
            filter(
                lambda n: n != "index"
                and (
                    len(rdms_list[0].pattern_descriptors[n])
                    == len(set(rdms_list[0].pattern_descriptors[n]))
                ),
                pdescs,
            )
        )
        target_pdesc = None
        if len(pdesc_candidates) > 0:
            target_pdesc = pdesc_candidates[0]
        if len(pdesc_candidates) > 1:
            warnings.warn(f'[concat] Multiple pattern descriptors found, using "{target_pdesc}"')
    else:
        assert (
            target_pdesc in rdms_list[0].pattern_descriptors.keys()
        ), "The provided descriptor is not a pattern descriptor"
        assert (
            len(rdms_list[0].pattern_descriptors[target_pdesc]) == rdms_list[0].n_cond
        ), "The provided descriptor is not unique"

    for rdm_new in rdms_list[1:]:
        assert isinstance(rdm_new, RDMs), "rdm for concat should be an RDMs"
        assert rdm_new.n_cond == rdms_list[0].n_cond, "rdm for concat had wrong shape"
        assert (
            rdm_new.dissimilarity_measure == rdms_list[0].dissimilarity_measure
        ), "appended rdm had wrong dissimilarity measure"
        if target_pdesc:
            # if we have a target descriptor, check if the order is the same
            auth_order = rdms_list[0].pattern_descriptors[target_pdesc]
            other_order = rdm_new.pattern_descriptors[target_pdesc]
            if not np.all(other_order == auth_order):
                # order varies; reorder this rdms object
                _, new_order = np.where(auth_order[:, None] == other_order)
                rdm_new.reorder(new_order)

    dissimilarities = np.concatenate([rdm.dissimilarities for rdm in rdms_list], axis=0)
    # Set dissimilarity measure if it's the same for all rdms in list
    if len(set(r.dissimilarity_measure for r in rdms_list)) == 1:
        dissimilarity_measure = rdms_list[0].dissimilarity_measure
    else:
        dissimilarity_measure = None
    rdm = RDMs(
        dissimilarities=dissimilarities,
        dissimilarity_measure=dissimilarity_measure,
        rdm_descriptors=rdm_descriptors,
        descriptors=descriptors,
        pattern_descriptors=rdms_list[0].pattern_descriptors,
    )
    return rdm


def permute_rdms(rdms: RDMs, p: NDArray | None = None) -> RDMs:
    """Permute rows, columns and corresponding pattern descriptors
    of RDM matrices according to a permutation vector

    Args:
        p (numpy.ndarray):
           permutation vector (values must be unique integers
           from 0 to n_cond of RDM matrix).
           If p = None, a random permutation vector is created.

    Returns:
        rdm_p(rsatoolbox.rdm.RDMs): the rdm object with a permuted matrix
            and pattern descriptors

    """
    if p is None:
        p = np.random.permutation(rdms.n_cond)
        print("No permutation vector specified," + " performing random permutation.")

    assert p.dtype == "int", "permutation vector must have integer entries."
    assert (
        min(p) == 0 and max(p) == rdms.n_cond - 1
    ), "permutation vector must have entries ranging from 0 to n_cond"
    assert (
        len(np.unique(p)) == rdms.n_cond
    ), "permutation vector must only have unique integer entries"

    rdm_mats = rdms.get_matrices()
    descriptors = rdms.descriptors.copy()
    rdm_descriptors = rdms.rdm_descriptors.copy()
    pattern_descriptors = rdms.pattern_descriptors.copy()

    # To easily reverse permutation later
    p_inv = np.arange(len(p))[np.argsort(p)]
    descriptors.update({"p_inv": p_inv})
    rdm_mats = rdm_mats[:, p, :]
    rdm_mats = rdm_mats[:, :, p]
    stims = np.array(pattern_descriptors["index"])
    pattern_descriptors.update({"index": list(stims[p].astype(np.str_))})

    rdms_p = RDMs(
        dissimilarities=rdm_mats,
        descriptors=descriptors,
        rdm_descriptors=rdm_descriptors,
        pattern_descriptors=pattern_descriptors,
    )
    return rdms_p


def inverse_permute_rdms(rdms: RDMs) -> RDMs:
    """Gimmick function to reverse the effect of permute_rdms()"""

    p_inv = rdms.descriptors["p_inv"]
    rdms_p = permute_rdms(rdms, p=p_inv)
    return rdms_p


def get_categorical_rdm(
        category_vector: Sequence | NDArray,
        category_name: str = "category",
        ) -> RDMs:
    """generates an RDM object containing a categorical RDM, i.e. RDM = 0
    if the category is the same and 1 if they are different

    Args:
        category_vector(iterable): a category index per condition
        category_name(String): name for the descriptor in the object, defaults
            to 'category'

    Returns:
        rsatoolbox.rdm.RDMs: constructed RDM

    """
    n = len(category_vector)
    rdm_list = []
    for i_cat in range(n):
        for j_cat in range(i_cat + 1, n):
            if isinstance(category_vector[i_cat], Iterable):
                comparisons = [
                    np.array(category_vector[i_cat][idx]) != np.array(category_vector[j_cat][idx])
                    for idx in range(len(category_vector[i_cat]))
                ]
                rdm_list.append(np.any(comparisons))
            else:
                rdm_list.append(category_vector[i_cat] != category_vector[j_cat])
    rdm = RDMs(
        np.array(rdm_list, dtype=float),
        pattern_descriptors={category_name: np.array(category_vector)},
    )
    return rdm
