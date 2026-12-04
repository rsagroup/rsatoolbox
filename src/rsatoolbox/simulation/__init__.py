# Imports all functions to be directly accessible under subpackage name
"""Simulation subpackage for rsatoolbox.

Exposes the data-simulation functions so that they can be used directly
under the subpackage name.
"""
from .sim import make_signal
from .sim import make_dataset
from .sim import make_design
