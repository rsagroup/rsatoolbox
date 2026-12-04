"""RDM subpackage for rsatoolbox.

Exposes the RDM classes and dissimilarity calculations so that they can be
used directly under the subpackage name.
"""
from .rdms import RDMs
from .rdms import concat
from .rdms import get_categorical_rdm
from .rdms import load_rdm
from .rdms import rdms_from_dict
from .transform import rank_transform
from .transform import sqrt_transform
from .transform import positive_transform
from .transform import transform
from .transform import minmax_transform
from .transform import geotopological_transform
from .transform import geodesic_transform
from .calc import calc_rdm
from .calc import calc_rdm_movie
from .calc import calc_rdm_euclidean
from .calc import calc_rdm_mahalanobis
from .calc import calc_rdm_crossnobis
from .calc import calc_rdm_correlation
from .calc_unbalanced import calc_rdm_unbalanced
from .compare import compare
from .compare import compare_correlation
from .compare import compare_cosine
from .compare import compare_kendall_tau
from .compare import compare_spearman
from .compare import compare_rho_a
from .compare import compare_correlation_cov_weighted
from .compare import compare_cosine_cov_weighted
from .compare import compare_neg_riemannian_distance
from .compare import get_v
