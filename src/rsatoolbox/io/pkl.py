"""Saving to and reading from pickle files.
"""
from __future__ import annotations
from typing import Union, Dict, IO
try:  # drop:py37 (backport)
    from importlib.metadata import version
except ModuleNotFoundError:
    from importlib_metadata import version
import pickle


def write_dict_pkl(fhandle: Union[str, IO], dictionary: Dict) -> None:
    """Write a nested dictionary of strings and arrays to a pickle file.

    Args:
        fhandle (Union[str, IO]): A filename or an opened writable file handle.
        dictionary (Dict): The dictionary to be saved.
    """
    if isinstance(fhandle, str):
        fhandle = open(fhandle, 'wb')
    dictionary['rsatoolbox_version'] = version('rsatoolbox')
    pickle.dump(dictionary, fhandle, protocol=-1)


def read_dict_pkl(fhandle: Union[str, IO]) -> Dict:
    """Read a nested dictionary of strings and arrays from a pickle file.

    Args:
        fhandle (Union[str, IO]): A filename or an opened readable file handle.

    Returns:
        Dict: The loaded dictionary.
    """
    if isinstance(fhandle, str):
        fhandle = open(fhandle, 'rb')
    data = pickle.load(fhandle)
    return data
