"""Moved to rsatoolbox.rdm.build

Deprecated: this module will be removed in rsatoolbox 1.1.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
import warnings
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from rsatoolbox.data.base import DatasetBase
    from rsatoolbox.rdm.measures import DissimilarityMeasure
    from rsatoolbox.rdm.rdms import RDMs


def _build_rdms(
            utv: NDArray,
            ds: DatasetBase,
            measure: DissimilarityMeasure,
            obs_desc_name: str | None,
            obs_desc_vals: NDArray | None = None,
            cv: str | None = None,
            noise: NDArray | None = None,
            label: str | None = None,
        ) -> RDMs:
    """Deprecated: moved to rsatoolbox.rdm.build; will be removed in rsatoolbox 1.1"""
    from rsatoolbox.rdm import build
    warnings.warn(
        'rsatoolbox.util.build_rdm._build_rdms is deprecated and will be removed in '
        'rsatoolbox 1.1; use rsatoolbox.rdm.build._build_rdms instead',
        DeprecationWarning, stacklevel=2)
    return build._build_rdms(utv, ds, measure, obs_desc_name, obs_desc_vals, cv, noise, label)
