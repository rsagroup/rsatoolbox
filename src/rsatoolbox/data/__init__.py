"""Data subpackage for rsatoolbox.

Exposes the dataset and its operations so that they can be used directly
under the subpackage name.
"""
from .computations import average_dataset
from .computations import average_dataset_by
from .dataset import Dataset
from .dataset import TemporalDataset
from .dataset import FramedDataset
from .dataset import load_dataset
from .dataset import dataset_from_dict
from .noise import cov_from_residuals
from .noise import prec_from_residuals
from .components import Components
from .noise import cov_from_measurements
from .noise import prec_from_measurements
from .noise import cov_from_unbalanced
from .noise import prec_from_unbalanced
from .noise import sigmak_from_measurements
