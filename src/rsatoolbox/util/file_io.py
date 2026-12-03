"""
saving to and reading from files
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Union, IO


def remove_file(file: Union[str, Path, IO]) -> None:
    """Delete a file from the OS if it exists.

    Args:
        file (Union[str, Path, IO]): A filename or an opened writable file.
    """
    if isinstance(file, (str, Path)) and os.path.exists(file):
        os.remove(file)
    elif hasattr(file, 'name') and os.path.exists(file.name):
        file.truncate(0)
