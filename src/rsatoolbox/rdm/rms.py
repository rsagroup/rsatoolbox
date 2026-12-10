"""Representational matrices (RMs): Shared base class for RDMs and RKMs

A stack of square, symmetric matrices over the same patterns, each stored as a
vector: its upper triangle, row by row. RDMs leave out the diagonal, which is
zero for dissimilarities; kernel matrices include it.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import IO, TYPE_CHECKING, ClassVar
from copy import deepcopy
from collections.abc import Iterable
import numpy as np
from rsatoolbox.rdm.combine import _mean
from rsatoolbox.util.descriptor_utils import format_descriptor
from rsatoolbox.util.descriptor_utils import num_index
from rsatoolbox.util.descriptor_utils import subset_descriptor
from rsatoolbox.util.descriptor_utils import check_descriptor_length_error
from rsatoolbox.util.descriptor_utils import append_descriptor
from rsatoolbox.util.descriptor_utils import desc_eq
from rsatoolbox.util.data_utils import extract_dict
from rsatoolbox.io.hdf5 import write_dict_hdf5
from rsatoolbox.io.pkl import write_dict_pkl
from rsatoolbox.util.file_io import remove_file
if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray
    from typing import Self


class RMs(ABC):
    """Representational matrices: the base class of RDMs and RKMs

    Not created directly: subclasses say whether the stored upper triangle
    includes the diagonal (includes_diagonal), and name their values, their
    measure and their per-matrix descriptors. Their constructors take the
    arguments in the order of this one.

    Args:
        values (numpy.ndarray): the matrices, as a 2d array (n_mat x the
            upper triangle), a 1d array for a single matrix, or a 3d array
            (n_mat x n_cond x n_cond), of which the upper triangle is used
        measure (str): a description of the measure, e.g. 'euclidean'
        descriptors (dict): descriptors with 1 value per object
        mat_descriptors (dict): descriptors with 1 value per matrix
        pattern_descriptors (dict): descriptors with 1 value per pattern

    Attributes:
        n_mat (int): number of matrices
        n_cond (int): number of patterns
    """

    # how the subclass calls its values, number of matrices, per-matrix
    # descriptors and measure; also the keys of to_dict
    _values_name: ClassVar[str]
    _n_mat_name: ClassVar[str]
    _mat_descriptors_name: ClassVar[str]
    _measure_name: ClassVar[str]
    # what the matrices are called in printouts, e.g. 'RDM(s)'
    _mat_label: ClassVar[str]

    values: NDArray
    measure: str | None
    descriptors: dict
    mat_descriptors: dict
    pattern_descriptors: dict
    n_mat: int
    n_cond: int

    @property
    @abstractmethod
    def includes_diagonal(self) -> bool:
        """Whether the stored upper triangle includes the diagonal"""

    def __init__(
        self,
        values: ArrayLike,
        measure: str | None = None,
        descriptors: dict | None = None,
        mat_descriptors: dict | None = None,
        pattern_descriptors: dict | None = None,
    ):
        self.values, self.n_mat, self.n_cond = _to_vectors(values, self.includes_diagonal)
        if descriptors is None:
            self.descriptors = {}
        else:
            self.descriptors = descriptors
        if mat_descriptors is None:
            self.mat_descriptors = {}
        else:
            for k, v in mat_descriptors.items():
                if not isinstance(v, Iterable) or isinstance(v, str):
                    mat_descriptors[k] = [v]
            check_descriptor_length_error(
                mat_descriptors, self._mat_descriptors_name, self.n_mat)
            self.mat_descriptors = mat_descriptors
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
        if "index" not in self.mat_descriptors:
            self.mat_descriptors["index"] = list(range(self.n_mat))
        self.measure = measure

    def __setstate__(self, state: dict) -> None:
        """Restores a pickled object, also one pickled under the subclass's names

        Objects pickled before the values, measure and per-matrix descriptors
        moved to this base class stored them under the subclass's names, e.g.
        'dissimilarities' for RDMs.
        """
        renamed = {
            self._values_name: 'values',
            self._n_mat_name: 'n_mat',
            self._mat_descriptors_name: 'mat_descriptors',
            self._measure_name: 'measure',
        }
        self.__dict__.update({renamed.get(k, k): v for k, v in state.items()})

    def __repr__(self) -> str:
        """
        defines string which is printed for the object
        """
        return (
            f"rsatoolbox.rdm.{self.__class__.__name__}(\n"
            f"{self._measure_name} = \n{self.measure}\n"
            f"{self._values_name} = \n{self.values}\n"
            f"descriptors = \n{self.descriptors}\n"
            f"{self._mat_descriptors_name} = \n{self.mat_descriptors}\n"
            f"pattern_descriptors = \n{self.pattern_descriptors}\n"
        )

    def __eq__(self, other: object) -> bool:
        """Test for equality
        This magic method gets called when you compare two
        objects: `rdms1 == rdms2`.
        True if the objects are of the same type, and
        values and descriptors are equal.

        Args:
            other: The second object to compare this one with

        Returns:
            bool: True if equal
        """
        if isinstance(other, type(self)):
            return all(
                [
                    np.all(self.values == other.values),
                    self.descriptors == other.descriptors,
                    desc_eq(self.mat_descriptors, other.mat_descriptors),
                    desc_eq(self.pattern_descriptors, other.pattern_descriptors),
                ]
            )
        return False

    def __str__(self) -> str:
        """
        defines the output of print
        """
        string_desc = format_descriptor(self.descriptors)
        mat_desc = format_descriptor(self.mat_descriptors)
        pattern_desc = format_descriptor(self.pattern_descriptors)
        matrix = self.get_matrices()[0]
        return (
            f"rsatoolbox.rdm.{self.__class__.__name__}\n"
            f"{self.n_mat} {self._mat_label} over {self.n_cond} conditions\n\n"
            f"{self._measure_name} = \n{self.measure}\n\n"
            f"{self._values_name}[0] = \n{matrix}\n\n"
            f"descriptors: \n{string_desc}\n"
            f"{self._mat_descriptors_name}: \n{mat_desc}\n"
            f"pattern_descriptors: \n{pattern_desc}\n"
        )

    def __getitem__(self, idx) -> Self:
        """
        allows indexing with []
        and iterating over the matrices with `for rdm in rdms:`
        """
        values = self.values[np.array(idx)].reshape(-1, self.values.shape[1])
        mat_descriptors = subset_descriptor(self.mat_descriptors, idx)
        return type(self)(
            values,
            self.measure,
            self.descriptors,
            mat_descriptors,
            self.pattern_descriptors,
        )

    def __len__(self) -> int:
        """
        The number of matrices in this stack.
        Together with __getitem__, allows `reversed(rdms)`.
        """
        return self.n_mat

    def get_vectors(self) -> NDArray:
        """Returns the matrices as np.ndarray with each matrix as a vector

        Returns:
            numpy.ndarray: one row per matrix, holding its upper triangle
        """
        return self.values

    def get_matrices(self) -> NDArray:
        """Returns the matrices as np.ndarray with each matrix as a matrix

        Returns:
            numpy.ndarray: n_mat x n_cond x n_cond
        """
        return _to_matrices(self.values, self.includes_diagonal)

    def copy(self) -> Self:
        """Return a copy of this object, with all properties
        equal to the original's

        Returns:
            Value copy
        """
        return type(self)(
            self.values.copy(),
            self.measure,
            deepcopy(self.descriptors),
            deepcopy(self.mat_descriptors),
            deepcopy(self.pattern_descriptors),
        )

    def subset_pattern(self, by: str, value) -> Self:
        """Returns a smaller object with patterns with certain descriptor values

        Args:
            by(String): the descriptor by which the subset selection
                        is made from pattern_descriptors
            value:      the value by which the subset selection is made
                        from pattern_descriptors

        Returns:
            object of the same type, with fewer patterns
        """
        if by is None:
            by = "index"
        if not isinstance(value, Iterable):
            value = [value]
        selection = num_index(self.pattern_descriptors[by], value)
        ix, iy = _triu_indices(self.n_cond, self.includes_diagonal)
        pattern_in_value = np.array([p in value for p in self.pattern_descriptors[by]])
        selection_xy = pattern_in_value[ix] & pattern_in_value[iy]
        return type(self)(
            self.values[:, selection_xy],
            self.measure,
            self.descriptors,
            self.mat_descriptors,
            extract_dict(self.pattern_descriptors, selection),
        )

    def subsample_pattern(self, by: str, value) -> Self:
        """Returns a subsampled object with repetitions if values are repeated

        The entries between two copies of the same pattern are set to NaN:
        they would repeat the entry of the pattern with itself, which is
        trivial to predict for models, so they need to be marked and excluded
        from the evaluation.

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value(s) by which the subset selection is made
                        from descriptors

        Returns:
            object of the same type, with subsampled patterns
        """
        if by is None:
            by = "index"
        desc = np.array(self.pattern_descriptors[by])  # desc is list-like
        if isinstance(value, (list, tuple, np.ndarray)):
            selection = [np.asarray(desc == i).nonzero()[0] for i in value]
            selection = np.concatenate(selection)
        else:
            selection = np.where(desc == value)[0]
        selection = np.sort(selection)
        matrices = self.get_matrices()[:, selection][:, :, selection]
        # pairs of two copies of the same pattern, other than a pattern with itself
        same_pattern = selection[:, None] == selection[None, :]
        copies = same_pattern & ~np.eye(len(selection), dtype=bool)
        matrices[:, copies] = np.nan
        return type(self)(
            matrices,
            self.measure,
            self.descriptors,
            self.mat_descriptors,
            extract_dict(self.pattern_descriptors, selection),
        )

    def subset(self, by: str, value) -> Self:
        """Returns a set of fewer matrices matching descriptor values

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value by which the subset selection is made
                        from descriptors

        Returns:
            object of the same type, with fewer matrices
        """
        if by is None:
            by = "index"
        selection = num_index(self.mat_descriptors[by], value)
        return type(self)(
            self.values[selection, :],
            self.measure,
            self.descriptors,
            extract_dict(self.mat_descriptors, selection),
            self.pattern_descriptors,
        )

    def subsample(self, by: str, value) -> Self:
        """Returns a subsampled object with repetitions if values are repeated

        Args:
            by(String): the descriptor by which the subset selection
                        is made from descriptors
            value:      the value by which the subset selection is made
                        from descriptors

        Returns:
            object of the same type, with subsampled matrices
        """
        if by is None:
            by = "index"
        desc = self.mat_descriptors[by]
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
        return type(self)(
            self.values[selection, :],
            self.measure,
            self.descriptors,
            extract_dict(self.mat_descriptors, selection),
            self.pattern_descriptors,
        )

    def append(self, other: Self) -> None:
        """appends matrices to the object
        They should have the same shape, type and measure as this object.
        Their pattern_descriptors and descriptors are ignored

        Args:
            other: the matrices to append, of the same type as this object
        """
        name = type(self).__name__
        assert isinstance(other, type(self)), f"appended object should be {name}"
        assert other.n_cond == self.n_cond, f"appended {name} had wrong shape"
        assert other.measure == self.measure, f"appended {name} had wrong measure"
        self.values = np.concatenate((self.values, other.values), axis=0)
        self.mat_descriptors = append_descriptor(self.mat_descriptors, other.mat_descriptors)
        self.n_mat = self.n_mat + other.n_mat

    def save(self, filename: str | IO, file_type: str = "hdf5", overwrite: bool = False) -> None:
        """saves the object into a file

        Args:
            filename(String): path to file to save to
                [or opened file]
            file_type(String): Type of file to create:
                hdf5: hdf5 file
                pkl: pickle file
            overwrite(Boolean): overwrites file if it already exists
        """
        rm_dict = self.to_dict()
        if overwrite:
            remove_file(filename)
        if file_type == "hdf5":
            write_dict_hdf5(filename, rm_dict)
        elif file_type == "pkl":
            write_dict_pkl(filename, rm_dict)

    def to_dict(self) -> dict:
        """converts the object into a dictionary, which can be saved to disk

        The keys are the names the subclass uses, e.g. 'dissimilarities' for
        RDMs.

        Returns:
            dict: dictionary containing all information required to
                recreate the object
        """
        return {
            self._values_name: self.values,
            "descriptors": self.descriptors,
            self._mat_descriptors_name: self.mat_descriptors,
            "pattern_descriptors": self.pattern_descriptors,
            self._measure_name: self.measure,
        }

    def reorder(self, new_order) -> None:
        """Reorder the patterns according to the index in new_order

        Args:
            new_order (numpy.ndarray): new order of patterns,
                vector of length equal to the number of patterns
        """
        matrices = self.get_matrices()
        matrices = matrices[(slice(None),) + np.ix_(new_order, new_order)]
        self.values = _to_vectors(matrices, self.includes_diagonal)[0]
        for dname, descriptors in self.pattern_descriptors.items():
            self.pattern_descriptors[dname] = [descriptors[idx] for idx in new_order]

    def sort_by(self, reindex: bool = True, **kwargs) -> None:
        """Reorder the patterns by sorting a descriptor

        Args:
            reindex (bool): whether to reset the 'index' descriptor
                following sorting

        Pass keyword arguments that correspond to descriptors,
        with value indicating the sort type. Supported methods:

            'alpha': sort alphabetically (using np.sort)

            list/np.array: specify the new order explicitly. Values should
                correspond to the descriptor values

        Examples:

            The following code sorts the 'condition' descriptor alphabetically:

            ::

                rdms.sort_by(condition='alpha')

            The following code sort the 'condition' descriptor in the order
            1, 3, 2, 4, 5:

            ::

                rdms.sort_by(condition=[1, 3, 2, 4, 5])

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

    def mean(self, weights=None) -> Self:
        """Average matrix of all matrices contained

        Args:
            weights (str or ndarray, optional): One of:
                None: No weighting applied
                str: Use the weights contained in the per-matrix descriptor with this name
                ndarray: Weights array of the shape of the values

        Returns:
            New object of the same type with one matrix
        """
        if str(weights) in self.mat_descriptors:
            weights = self.mat_descriptors[weights]
        return type(self)(
            np.array([_mean(self.values, weights)]),
            self.measure,
            deepcopy(self.descriptors),
            None,
            deepcopy(self.pattern_descriptors),
        )


def _to_vectors(x: ArrayLike, includes_diagonal: bool) -> tuple[NDArray, int, int]:

    """Matrices in vector form: their upper triangles

    Args:
        x (numpy.ndarray): matrices as a 1d vector, 2d stack of vectors or 3d
            stack of matrices
        includes_diagonal (bool): whether the upper triangle includes the
            diagonal

    Returns:
        tuple: the 2d stack of vectors, the number of matrices and the number
            of conditions
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        return x, x.shape[0], _n_cond_from_length(x.shape[1], includes_diagonal)
    if x.ndim == 3:
        n_cond = x.shape[1]
        ix, iy = _triu_indices(n_cond, includes_diagonal)
        return x[:, ix, iy], x.shape[0], n_cond
    raise ValueError(f'Invalid number of dimensions for a stack of matrices: [{x.ndim}]')


def _to_matrices(vectors: NDArray, includes_diagonal: bool) -> NDArray:
    """Matrices in matrix form, from their upper triangles

    Entries that are not stored (the diagonal, if not included) are zero.
    """
    n_cond = _n_cond_from_length(vectors.shape[1], includes_diagonal)
    ix, iy = _triu_indices(n_cond, includes_diagonal)
    matrices = np.zeros((vectors.shape[0], n_cond, n_cond))
    matrices[:, ix, iy] = vectors
    matrices[:, iy, ix] = vectors
    return matrices


def _triu_indices(n_cond: int, includes_diagonal: bool) -> tuple[NDArray, NDArray]:
    """Row and column indices of the upper triangle, in the order it is stored"""
    return np.triu_indices(n_cond, 0 if includes_diagonal else 1)


def _n_cond_from_length(length: int, includes_diagonal: bool) -> int:
    """The number of conditions n whose upper triangle has the given length

    With the diagonal the upper triangle has n * (n + 1) / 2 entries, without
    it n * (n - 1) / 2.
    """
    sign = 1 if includes_diagonal else -1
    n_cond = round((np.sqrt(8 * length + 1) - sign) / 2)
    if n_cond * (n_cond + sign) // 2 != length:
        raise ValueError(
            f"A vector has length n * (n {'+' if includes_diagonal else '-'} 1) / 2 "
            f"for n conditions; {length} is not")
    return n_cond
