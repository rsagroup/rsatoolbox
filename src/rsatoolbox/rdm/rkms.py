"""Representational kernel matrices (RKMs)

A kernel matrix holds the inner products between the condition patterns.
Unlike in an RDM, its diagonal carries information: the squared norms of the
patterns. RKMs stores each kernel matrix as its upper triangle, including the
diagonal.
"""
from __future__ import annotations
from typing import IO, TYPE_CHECKING
from copy import deepcopy
from collections.abc import Iterable
import numpy as np
from numpy import ndarray
from rsatoolbox.rdm.combine import _mean
from rsatoolbox.util.descriptor_utils import format_descriptor
from rsatoolbox.util.descriptor_utils import num_index
from rsatoolbox.util.descriptor_utils import subset_descriptor
from rsatoolbox.util.descriptor_utils import check_descriptor_length_error
from rsatoolbox.util.descriptor_utils import append_descriptor
from rsatoolbox.util.descriptor_utils import dict_to_list
from rsatoolbox.util.descriptor_utils import desc_eq
from rsatoolbox.util.data_utils import extract_dict
from rsatoolbox.io.hdf5 import read_dict_hdf5, write_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl, write_dict_pkl
from rsatoolbox.util.file_io import remove_file
if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


class RKMs:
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

    values: ndarray
    kernel_measure: str | None
    descriptors: dict
    rkm_descriptors: dict
    pattern_descriptors: dict

    def __init__(
        self,
        values,
        kernel_measure=None,
        descriptors=None,
        rkm_descriptors=None,
        pattern_descriptors=None,
    ):
        self.values, self.n_rkm, self.n_cond = _to_vectors(values)
        if descriptors is None:
            self.descriptors = {}
        else:
            self.descriptors = descriptors
        if rkm_descriptors is None:
            self.rkm_descriptors = {}
        else:
            for k, v in rkm_descriptors.items():
                if not isinstance(v, Iterable) or isinstance(v, str):
                    rkm_descriptors[k] = [v]
            check_descriptor_length_error(rkm_descriptors, "rkm_descriptors", self.n_rkm)
            self.rkm_descriptors = rkm_descriptors
        if pattern_descriptors is None:
            self.pattern_descriptors = {}
        else:
            for k, v in pattern_descriptors.items():
                if not isinstance(v, Iterable) or isinstance(v, str):
                    pattern_descriptors[k] = [v]
            check_descriptor_length_error(pattern_descriptors, "pattern_descriptors", self.n_cond)
            self.pattern_descriptors = pattern_descriptors
        if "index" not in self.pattern_descriptors:
            self.pattern_descriptors["index"] = list(range(self.n_cond))
        if "index" not in self.rkm_descriptors:
            self.rkm_descriptors["index"] = list(range(self.n_rkm))
        self.kernel_measure = kernel_measure

    def __repr__(self):
        """
        defines string which is printed for the object
        """
        return (
            f"rsatoolbox.rdm.{self.__class__.__name__}(\n"
            f"kernel_measure = \n{self.kernel_measure}\n"
            f"values = \n{self.values}\n"
            f"descriptors = \n{self.descriptors}\n"
            f"rkm_descriptors = \n{self.rkm_descriptors}\n"
            f"pattern_descriptors = \n{self.pattern_descriptors}\n"
        )

    def __eq__(self, other: object) -> bool:
        """True if the other object is an RKMs with equal values and descriptors

        Args:
            other (RKMs): the RKMs object to compare this one with

        Returns:
            bool: True if equal
        """
        if isinstance(other, RKMs):
            return all(
                [
                    np.all(self.values == other.values),
                    self.descriptors == other.descriptors,
                    desc_eq(self.rkm_descriptors, other.rkm_descriptors),
                    desc_eq(self.pattern_descriptors, other.pattern_descriptors),
                ]
            )
        return False

    def __str__(self):
        """
        defines the output of print
        """
        string_desc = format_descriptor(self.descriptors)
        rkm_desc = format_descriptor(self.rkm_descriptors)
        pattern_desc = format_descriptor(self.pattern_descriptors)
        kernel = self.get_matrices()[0]
        return (
            f"rsatoolbox.rdm.{self.__class__.__name__}\n"
            f"{self.n_rkm} kernel matrices over {self.n_cond} conditions\n\n"
            f"kernel_measure = \n{self.kernel_measure}\n\n"
            f"values[0] = \n{kernel}\n\n"
            f"descriptors: \n{string_desc}\n"
            f"rkm_descriptors: \n{rkm_desc}\n"
            f"pattern_descriptors: \n{pattern_desc}\n"
        )

    def __getitem__(self, idx):
        """
        allows indexing with []
        and iterating over RKMs with `for rkm in rkms:`
        """
        values = self.values[np.array(idx)].reshape(-1, self.values.shape[1])
        rkm_descriptors = subset_descriptor(self.rkm_descriptors, idx)
        return RKMs(
            values,
            kernel_measure=self.kernel_measure,
            descriptors=self.descriptors,
            rkm_descriptors=rkm_descriptors,
            pattern_descriptors=self.pattern_descriptors,
        )

    def __len__(self) -> int:
        """
        The number of kernel matrices in this stack.
        Together with __getitem__, allows `reversed(rkms)`.
        """
        return self.n_rkm

    def get_vectors(self) -> ndarray:
        """Returns the kernel matrices as vectors

        Returns:
            numpy.ndarray: one row per kernel matrix, holding its upper
                triangle including the diagonal
        """
        return self.values

    def get_matrices(self) -> ndarray:
        """Returns the kernel matrices as matrices

        Returns:
            numpy.ndarray: n_rkm x n_cond x n_cond
        """
        return _to_matrices(self.values)

    def copy(self) -> RKMs:
        """Return a copy of this object, with all properties
        equal to the original's

        Returns:
            RKMs: Value copy
        """
        return RKMs(
            values=self.values.copy(),
            kernel_measure=self.kernel_measure,
            descriptors=deepcopy(self.descriptors),
            rkm_descriptors=deepcopy(self.rkm_descriptors),
            pattern_descriptors=deepcopy(self.pattern_descriptors),
        )

    def subset_pattern(self, by, value):
        """Returns a smaller RKMs with patterns with certain descriptor values

        Args:
            by(String): the descriptor by which the subset selection
                        is made from pattern_descriptors
            value:      the value by which the subset selection is made
                        from pattern_descriptors

        Returns:
            RKMs object, with fewer patterns
        """
        if by is None:
            by = "index"
        if not isinstance(value, Iterable):
            value = [value]
        selection = num_index(self.pattern_descriptors[by], value)
        ix, iy = np.triu_indices(self.n_cond)
        pattern_in_value = np.array([p in value for p in self.pattern_descriptors[by]])
        selection_xy = pattern_in_value[ix] & pattern_in_value[iy]
        return RKMs(
            values=self.values[:, selection_xy],
            kernel_measure=self.kernel_measure,
            descriptors=self.descriptors,
            rkm_descriptors=self.rkm_descriptors,
            pattern_descriptors=extract_dict(self.pattern_descriptors, selection),
        )

    def subsample_pattern(self, by, value):
        """Returns a subsampled RKMs with repetitions if values are repeated

        The entries between two copies of the same pattern are set to NaN:
        they would repeat that pattern's squared norm, which is trivial to
        predict for models, so they need to be excluded from the evaluation.
        The diagonal is kept.

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value(s) by which the subset selection is made
                        from descriptors

        Returns:
            RKMs object, with subsampled patterns
        """
        if by is None:
            by = "index"
        desc = np.array(self.pattern_descriptors[by])
        if isinstance(value, (list, tuple, np.ndarray)):
            selection = [np.asarray(desc == i).nonzero()[0] for i in value]
            selection = np.concatenate(selection)
        else:
            selection = np.where(desc == value)[0]
        selection = np.sort(selection)
        values = self.get_matrices()[:, selection][:, :, selection]
        copies = (selection[:, None] == selection[None, :]) & ~np.eye(len(selection), dtype=bool)
        values[:, copies] = np.nan
        return RKMs(
            values=values,
            kernel_measure=self.kernel_measure,
            descriptors=self.descriptors,
            rkm_descriptors=self.rkm_descriptors,
            pattern_descriptors=extract_dict(self.pattern_descriptors, selection),
        )

    def subset(self, by, value):
        """Returns a set of fewer kernel matrices matching descriptor values

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value by which the subset selection is made
                        from descriptors

        Returns:
            RKMs object, with fewer kernel matrices
        """
        if by is None:
            by = "index"
        selection = num_index(self.rkm_descriptors[by], value)
        return RKMs(
            values=self.values[selection, :],
            kernel_measure=self.kernel_measure,
            descriptors=self.descriptors,
            rkm_descriptors=extract_dict(self.rkm_descriptors, selection),
            pattern_descriptors=self.pattern_descriptors,
        )

    def subsample(self, by, value):
        """Returns a subsampled RKMs with repetitions if values are repeated

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value by which the subset selection is made
                        from descriptors

        Returns:
            RKMs object, with subsampled kernel matrices
        """
        if by is None:
            by = "index"
        desc = self.rkm_descriptors[by]
        selection = []
        if isinstance(value, (list, tuple, np.ndarray)):
            for i in value:
                for j, d in enumerate(desc):
                    if d == i:
                        selection.append(j)
        else:
            for j, d in enumerate(desc):
                if d == value:
                    selection.append(j)
        return RKMs(
            values=self.values[selection, :],
            kernel_measure=self.kernel_measure,
            descriptors=self.descriptors,
            rkm_descriptors=extract_dict(self.rkm_descriptors, selection),
            pattern_descriptors=self.pattern_descriptors,
        )

    def append(self, rkm):
        """appends kernel matrices to the object
        They should have the same shape and kernel measure as this object.
        Their pattern_descriptors and descriptors are ignored

        Args:
            rkm(rsatoolbox.rdm.RKMs): the kernel matrices to append
        """
        assert isinstance(rkm, RKMs), "appended rkm should be an RKMs"
        assert rkm.n_cond == self.n_cond, "appended rkm had wrong shape"
        assert (
            rkm.kernel_measure == self.kernel_measure
        ), "appended rkm had wrong kernel measure"
        self.values = np.concatenate((self.values, rkm.values), axis=0)
        self.rkm_descriptors = append_descriptor(self.rkm_descriptors, rkm.rkm_descriptors)
        self.n_rkm = self.n_rkm + rkm.n_rkm

    def save(self, filename, file_type="hdf5", overwrite=False):
        """saves the RKMs object into a file

        Args:
            filename(String): path to file to save to
                [or opened file]
            file_type(String): Type of file to create:
                hdf5: hdf5 file
                pkl: pickle file
            overwrite(Boolean): overwrites file if it already exists
        """
        rkm_dict = self.to_dict()
        if overwrite:
            remove_file(filename)
        if file_type == "hdf5":
            write_dict_hdf5(filename, rkm_dict)
        elif file_type == "pkl":
            write_dict_pkl(filename, rkm_dict)

    def to_dict(self):
        """converts the object into a dictionary, which can be saved to disk

        Returns:
            rkm_dict(dict): dictionary containing all information required to
                recreate the RKMs object
        """
        rkm_dict = {}
        rkm_dict["values"] = self.values
        rkm_dict["descriptors"] = self.descriptors
        rkm_dict["rkm_descriptors"] = self.rkm_descriptors
        rkm_dict["pattern_descriptors"] = self.pattern_descriptors
        rkm_dict["kernel_measure"] = self.kernel_measure
        return rkm_dict

    def reorder(self, new_order):
        """Reorder the patterns according to the index in new_order

        Args:
            new_order (numpy.ndarray): new order of patterns,
                vector of length equal to the number of patterns
        """
        matrices = self.get_matrices()
        matrices = matrices[(slice(None),) + np.ix_(new_order, new_order)]
        self.values = _to_vectors(matrices)[0]
        for dname, descriptors in self.pattern_descriptors.items():
            self.pattern_descriptors[dname] = [descriptors[idx] for idx in new_order]

    def sort_by(self, reindex: bool = True, **kwargs):
        """Reorder the patterns by sorting a descriptor

        Works as RDMs.sort_by, e.g. rkms.sort_by(condition='alpha').

        Args:
            reindex (bool): whether to reset the 'index' descriptor
                following sorting

        Raises:
            ValueError: Raised if the method chosen is not implemented
        """
        for dname, method in kwargs.items():
            if method == "alpha":
                descriptor = self.pattern_descriptors[dname]
                self.reorder(np.argsort(descriptor, kind="stable"))
            elif isinstance(method, (list, np.ndarray)):
                # in this case, `method` is the desired descriptor order
                new_order = method
                descriptor = self.pattern_descriptors[dname]
                if not set(descriptor).issubset(new_order):
                    raise ValueError(
                        f"Expected {method} to be a permutation \
                            or subset of {descriptor}"
                    )
                # convert to indices to use `reorder` method
                self.reorder([list(descriptor).index(x) for x in new_order])
            else:
                raise ValueError(f"Unknown sorting method: {method}")
        if reindex:
            self.pattern_descriptors["index"] = list(range(self.n_cond))

    def mean(self, weights=None):
        """Average kernel matrix of all kernel matrices contained

        Args:
            weights (str or ndarray, optional): One of:
                None: No weighting applied
                str: Use the weights contained in the `rkm_descriptor` with this name
                ndarray: Weights array of the shape of RKMs.values

        Returns:
            `rsatoolbox.rdm.rkms.RKMs`: New RKMs object with one kernel matrix
        """
        if str(weights) in self.rkm_descriptors:
            weights = self.rkm_descriptors[weights]
        return RKMs(
            values=np.array([_mean(self.values, weights)]),
            kernel_measure=self.kernel_measure,
            descriptors=deepcopy(self.descriptors),
            pattern_descriptors=deepcopy(self.pattern_descriptors),
        )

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


def _to_vectors(x: ndarray) -> tuple[ndarray, int, int]:
    """Kernel matrices in vector form: the upper triangle including the diagonal

    Args:
        x (numpy.ndarray): kernel matrices as a 1d vector, 2d stack of
            vectors or 3d stack of matrices

    Returns:
        tuple: the 2d stack of vectors, the number of kernel matrices and
            the number of conditions
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        return x, x.shape[0], _n_cond_from_length(x.shape[1])
    if x.ndim == 3:
        n_cond = x.shape[1]
        ix, iy = np.triu_indices(n_cond)
        return x[:, ix, iy], x.shape[0], n_cond
    raise ValueError(f'Invalid number of dimensions for kernel matrices: [{x.ndim}]')


def _to_matrices(vectors: ndarray) -> ndarray:
    """Kernel matrices in matrix form, from the upper triangle including the diagonal"""
    n_cond = _n_cond_from_length(vectors.shape[1])
    ix, iy = np.triu_indices(n_cond)
    matrices = np.empty((vectors.shape[0], n_cond, n_cond))
    matrices[:, ix, iy] = vectors
    matrices[:, iy, ix] = vectors
    return matrices


def _n_cond_from_length(length: int) -> int:
    """The number of conditions n of a vector of length n * (n + 1) / 2"""
    n_cond = round((np.sqrt(8 * length + 1) - 1) / 2)
    if n_cond * (n_cond + 1) // 2 != length:
        raise ValueError(
            f'A kernel vector has length n * (n + 1) / 2 for n conditions; {length} is not')
    return n_cond
