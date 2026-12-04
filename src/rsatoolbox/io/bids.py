"""Mapping data files in a Brain Imaging Data Structure (BIDS) layout.
"""
from __future__ import annotations
from glob import glob
import json
import os
from os.path import join, isdir, relpath, normpath, basename
from typing import TYPE_CHECKING, List, Optional, Dict, Any
from rsatoolbox.io.optional import import_nibabel
import pandas
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from pandas import DataFrame


class BidsFile:
    """A file in a BIDS layout, with its entities parsed from the path.

    Args:
        relpath (str): path of the file relative to the BIDS root.
        layout (BidsLayout): the layout the file belongs to.

    Attributes:
        relpath (str): path of the file relative to the BIDS root.
        layout (BidsLayout): the layout the file belongs to.
        sub (Optional[str]): subject label.
        ses (Optional[str]): session label.
        run (Optional[str]): run label.
        task (Optional[str]): task label.
        space (Optional[str]): space label.
        modality (Optional[str]): modality directory name.
        derivative (Optional[str]): name of the derivative pipeline, if any.
        desc (Optional[str]): description label.
        suffix (str): filename suffix.
        ext (str): file extension.
    """

    _meta: Optional[BidsJsonFile]
    sub: Optional[str]
    ses: Optional[str]
    run: Optional[str]
    task: Optional[str]
    space: Optional[str]
    modality: Optional[str]
    derivative: Optional[str]
    desc: Optional[str]
    suffix: str
    ext: str

    def __init__(self, relpath: str, layout: BidsLayout) -> None:
        self.relpath = relpath
        self.layout = layout
        self._meta = None
        self._deconstruct()

    def _deconstruct(self) -> None:
        """Parses the BIDS entities from the relative path."""
        parts = normpath(self.relpath).split(os.sep)
        fname = basename(self.relpath)
        if parts[0] == 'derivatives':
            self.derivative = parts[1]
            parts = parts[2:]
        else:
            self.derivative = None
        self.sub = self._findEntity('sub', fname)
        self.ses = self._findEntity('ses', fname)
        self.run = self._findEntity('run', fname)
        self.task = self._findEntity('task', fname)
        self.space = self._findEntity('space', fname)
        if len(parts) > 1:
            if self.ses:
                self.modality = parts[2]
            else:
                self.modality = parts[1]
        self.desc = self._findEntity('desc', fname)
        suffix_ext = fname.split('_')[-1]
        self.suffix = suffix_ext.split('.')[0]
        self.ext = '.'.join(suffix_ext.split('.')[1:])

    def _findEntity(self, entity: str, in_fname: str) -> Optional[str]:
        """Finds the value of a BIDS entity in a file name.

        Args:
            entity (str): the entity key, e.g. 'sub'.
            in_fname (str): the file name to search.

        Returns:
            Optional[str]: the entity value, or None if not present.
        """
        in_fname.split('_')
        for ent_seg in in_fname.split('_'):
            if ent_seg.startswith(f'{entity}-'):
                return ent_seg.replace(f'{entity}-', '')

    @property
    def fpath(self) -> str:
        """str: Absolute path of the file."""
        return self.layout.abs_path(self)

    def get_meta(self) -> Dict[str, Any]:
        """Returns the metadata from the JSON sidecar file.

        Returns:
            Dict[str, Any]: the metadata.
        """
        if self._meta is None:
            self._meta = self.layout.find_meta_for(self)
        return self._meta.get_data()

    def get_table_sibling(self, desc: str, suffix: str) -> BidsTableFile:
        """Finds a tabular file with the same entities but a different desc and suffix.

        Args:
            desc (str): description label of the sibling.
            suffix (str): suffix of the sibling.

        Returns:
            BidsTableFile: the sibling file.
        """
        return self.layout.find_table_sibling_of(self, desc, suffix)


class BidsTableFile(BidsFile):
    """A tab-separated table file in a BIDS layout."""

    def get_frame(self) -> DataFrame:
        """Reads the table.

        Returns:
            DataFrame: the table contents.
        """
        return pandas.read_csv(self.fpath, sep='\t')


class BidsJsonFile(BidsFile):
    """A JSON file in a BIDS layout.

    Args:
        relpath (str): path of the file relative to the BIDS root.
        layout (BidsLayout): the layout the file belongs to.
    """

    _data: Optional[Dict]

    def __init__(self, relpath: str, layout: BidsLayout) -> None:
        super().__init__(relpath, layout)
        self._data = None

    def get_data(self) -> Dict:
        """Reads the JSON data (cached after the first call).

        Returns:
            Dict: the JSON contents.
        """
        if self._data is None:
            with open(self.fpath) as fhandle:
                self._data = json.load(fhandle)
        return self._data


class BidsMriFile(BidsFile):
    """An MRI image file in a BIDS layout.

    Args:
        relpath (str): path of the file relative to the BIDS root.
        layout (BidsLayout): the layout the file belongs to.
        nibabel (Any): the nibabel module used to load the image.
    """

    def __init__(self, relpath: str, layout: BidsLayout, nibabel: Any) -> None:
        self.nibabel = nibabel
        super().__init__(relpath, layout)

    def get_data(self) -> NDArray:
        """Loads the image data.

        Returns:
            np.ndarray: the image data.
        """
        return self.nibabel.load(self.fpath).get_fdata()

    def get_events(self) -> DataFrame:
        """Reads the events table belonging to this image.

        Returns:
            DataFrame: the events table.
        """
        return self.layout.find_events_for(self).get_frame()

    def get_mri_sibling(self, desc: str, suffix: str) -> BidsMriFile:
        """Finds an MRI file with the same entities but a different desc and suffix.

        Args:
            desc (str): description label of the sibling.
            suffix (str): suffix of the sibling.

        Returns:
            BidsMriFile: the sibling file.
        """
        return self.layout.find_mri_sibling_of(self, desc, suffix)

    def get_key(self) -> BidsTableFile:
        """Finds the table key file describing this derivative image.

        Returns:
            BidsTableFile: the key file.
        """
        return self.layout.find_table_key_for(self)


class BidsLayout:
    """Brain Imaging Data Structure (BIDS) directory layout.

    Args:
        path (str): path to the root of the BIDS directory.
        nibabel (Any, optional): the nibabel module. Default is None, in which
            case it is imported when needed.
    """

    _path: str
    _nibabel: Optional[Any]

    def __init__(self, path: str, nibabel: Optional[Any] = None) -> None:
        self._path = path
        self._nibabel = nibabel

    def abs_path(self, file: BidsFile) -> str:
        """Returns the absolute path of a file in this layout.

        Args:
            file (BidsFile): the file.

        Returns:
            str: absolute path.
        """
        return join(self._path, file.relpath)

    def _replace(self, base: BidsFile, replace_entities: Dict) -> str:
        """Constructs a relative path from a file with some entities replaced.

        Args:
            base (BidsFile): file to inherit entities from.
            replace_entities (Dict): entities to replace.

        Returns:
            str: the relative path.
        """

        def replace_or_inherit(base: BidsFile, entity: str) -> Optional[str]:
            """Returns the replaced entity value or the one of the base file."""
            if entity in replace_entities:
                return replace_entities[entity]
            return getattr(base, entity)

        path_segs = []
        derivative = replace_or_inherit(base, 'derivative')
        path_segs += ['derivatives', derivative] if derivative else []
        sub = replace_or_inherit(base, 'sub')
        path_segs += [f'sub-{sub}'] if sub else []
        ses = replace_or_inherit(base, 'ses')
        path_segs += [f'ses-{ses}'] if ses else []
        modality = replace_or_inherit(base, 'modality')
        path_segs += [modality] if modality else []

        fname_segs = [f'sub-{sub}']
        fname_segs += [f'ses-{ses}'] if ses else []
        task = replace_or_inherit(base, 'task')
        fname_segs += [f'task-{task}'] if task else []
        run = replace_or_inherit(base, 'run')
        fname_segs += [f'run-{run}'] if run else []
        space = replace_or_inherit(base, 'space')
        fname_segs += [f'space-{space}'] if space else []
        desc = replace_or_inherit(base, 'desc')
        fname_segs += [f'desc-{desc}'] if desc else []
        suffix = replace_or_inherit(base, 'suffix')
        ext = replace_or_inherit(base, 'ext')
        fname_segs += [f'{suffix}.{ext}']
        path_segs += ['_'.join(fname_segs)]
        return join(*path_segs)

    def find_meta_for(self, base: BidsFile) -> BidsJsonFile:
        """Finds the JSON sidecar file for a file.

        Args:
            base (BidsFile): the file.

        Returns:
            BidsJsonFile: the sidecar file.
        """
        fpath = self._replace(base, dict(ext='json'))
        return BidsJsonFile(fpath, self)

    def find_events_for(self, base: BidsFile) -> BidsTableFile:
        """Finds the raw events table for a file.

        Args:
            base (BidsFile): the file.

        Returns:
            BidsTableFile: the events file.
        """
        fpath = self._replace(
            base,
            dict(
                derivative=None,
                space=None,
                desc=None,
                suffix='events',
                ext='tsv'
            )
        )
        return BidsTableFile(fpath, self)

    def find_table_key_for(self, base: BidsFile) -> BidsTableFile:
        """Finds the table key file for a derivative file.

        Args:
            base (BidsFile): the file.

        Returns:
            BidsTableFile: the key file.
        """
        path_segs = ['derivatives', base.derivative] if base.derivative else []
        path_segs += [f'desc-{base.desc}_{base.suffix}.tsv']
        return BidsTableFile(join(*path_segs), self)

    def find_table_sibling_of(self, base: BidsFile, desc: str, suffix: str
                              ) -> BidsTableFile:
        """Finds a tabular file with the same entities but a different desc and suffix.

        Args:
            base (BidsFile): the file.
            desc (str): description label of the sibling.
            suffix (str): suffix of the sibling.

        Returns:
            BidsTableFile: the sibling file.
        """
        fpath = self._replace(
            base,
            dict(
                desc=desc,
                suffix=suffix,
                ext='tsv',
                space=None
            )
        )
        return BidsTableFile(fpath, self)

    def find_mri_sibling_of(self, base: BidsMriFile, desc: str, suffix: str
                            ) -> BidsMriFile:
        """Finds an MRI file with the same entities but a different desc and suffix.

        Args:
            base (BidsMriFile): the file.
            desc (str): description label of the sibling.
            suffix (str): suffix of the sibling.

        Returns:
            BidsMriFile: the sibling file.
        """
        fpath = self._replace(base, dict(desc=desc, suffix=suffix))
        return BidsMriFile(fpath, self, self._nibabel)

    def find_mri_derivative_files(
                self,
                derivative: str,
                desc: str,
                tasks: Optional[List[str]] = None
            ) -> List[BidsMriFile]:
        """Finds MRI files of a derivative pipeline.

        Args:
            derivative (str): name of the derivative pipeline.
            desc (str): description label to filter by.
            tasks (List[str], optional): tasks to include. Default is None, which
                includes all tasks.

        Returns:
            List[BidsMriFile]: the matching files.

        Raises:
            ValueError: when the derivative directory does not exist.
        """
        deriv_dir = join(self._path, 'derivatives', derivative)
        if not isdir(deriv_dir):
            raise ValueError(f'Derivative directory not found: {deriv_dir}')

        fpaths = sorted(glob(join(deriv_dir, '**', 'sub-*'), recursive=True))
        # filter by DESC
        fpaths = [f for f in fpaths if f'desc-{desc}' in f]
        # filter out meta files
        fpaths = [f for f in fpaths if not f.endswith('.json')]
        # filter by TASK
        if tasks is not None:
            subset = []
            for task in tasks:
                subset += [f for f in fpaths if f'task-{task}' in f]
            fpaths = subset
        self._nibabel = import_nibabel(self._nibabel)
        return [BidsMriFile(relpath(f, self._path), self, self._nibabel)
                for f in fpaths]
