"""Dissimilarity measures and kernel measures

Each dissimilarity measure that calc_rdm supports has a class here. Pass one
of these objects as the method of calc_rdm to set the parameters of the
measure, e.g. calc_rdm(dataset, method=Minkowski(degree=1)). Passing the name
of the measure instead, e.g. method='minkowski', uses the default parameters.

The kernel measures work the same way for calc_rkm, e.g.
calc_rkm(dataset, method=InnerProduct(remove_mean=True)).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar, Optional, Union
import warnings


@dataclass(frozen=True)
class DissimilarityMeasure:
    """Base class for dissimilarity measures

    Subclasses define the name of the measure, which is the method name
    calc_rdm accepts for it; the label that RDMs computed with it carry as
    their dissimilarity_measure; and their parameters, if any, as dataclass
    fields.
    """
    name: ClassVar[str]
    label: ClassVar[str]


@dataclass(frozen=True)
class Euclidean(DissimilarityMeasure):
    """Squared Euclidean distance, divided by the number of channels"""
    name: ClassVar[str] = 'euclidean'
    label: ClassVar[str] = 'squared euclidean'


@dataclass(frozen=True)
class Correlation(DissimilarityMeasure):
    """Correlation distance: 1 minus the Pearson correlation of two patterns"""
    name: ClassVar[str] = 'correlation'
    label: ClassVar[str] = 'correlation'


@dataclass(frozen=True)
class Mahalanobis(DissimilarityMeasure):
    """Squared Mahalanobis distance, divided by the number of channels

    The noise precision matrix is calc_rdm's noise argument; without it, the
    distance is the squared Euclidean distance.
    """
    name: ClassVar[str] = 'mahalanobis'
    label: ClassVar[str] = 'squared mahalanobis'


@dataclass(frozen=True)
class Crossnobis(DissimilarityMeasure):
    """Crossvalidated squared Mahalanobis distance, divided by the number of channels

    The folds are given by calc_rdm's cv_descriptor, the noise precision matrix
    by its noise argument.
    """
    name: ClassVar[str] = 'crossnobis'
    label: ClassVar[str] = 'crossnobis'


@dataclass(frozen=True)
class Minkowski(DissimilarityMeasure):
    """Minkowski distance: the sum over channels of ``|x - y| ** degree``,
    by default followed by the root of that degree

    Args:
        degree (float): the exponent; 1 gives the city-block distance,
            2 the Euclidean distance (not divided by the number of channels)
        root (bool): whether to take the root of the sum
    """
    name: ClassVar[str] = 'minkowski'
    label: ClassVar[str] = 'minkowski'
    degree: float = 2
    root: bool = True


@dataclass(frozen=True)
class Poisson(DissimilarityMeasure):
    """Symmetrized KL-divergence between Poisson distributions

    Before the distances are computed, each measurement m is combined with a
    prior: (m + prior_lambda * prior_weight) / (1 + prior_weight).

    Args:
        prior_lambda (float): mean of the prior
        prior_weight (float): weight of the prior relative to one observation
    """
    name: ClassVar[str] = 'poisson'
    label: ClassVar[str] = 'poisson'
    prior_lambda: float = 1.0
    prior_weight: float = 0.1


@dataclass(frozen=True)
class PoissonCV(DissimilarityMeasure):
    """Crossvalidated symmetrized KL-divergence between Poisson distributions

    The folds are given by calc_rdm's cv_descriptor. The priors work as for
    Poisson.

    Args:
        prior_lambda (float): mean of the prior
        prior_weight (float): weight of the prior relative to one observation
    """
    name: ClassVar[str] = 'poisson_cv'
    label: ClassVar[str] = 'poisson_cv'
    prior_lambda: float = 1.0
    prior_weight: float = 0.1


@dataclass(frozen=True)
class _DotProduct(DissimilarityMeasure):
    """Labels the output of calc_rdm_dotproduct; temporary, until RKMs replace it

    Not registered in _MEASURES, so calc_rdm doesn't accept it.
    """
    name: ClassVar[str] = 'dotproduct'
    label: ClassVar[str] = 'dotproduct'


_MEASURES = {
    measure.name: measure
    for measure in (Euclidean, Correlation, Mahalanobis, Crossnobis, Minkowski, Poisson, PoissonCV)
}


def _resolve_method(
        method: Union[str, DissimilarityMeasure],
        prior_lambda: Optional[float] = None,
        prior_weight: Optional[float] = None,
        ) -> DissimilarityMeasure:
    """The measure that calc_rdm's method argument asks for

    A name gives the measure with its default parameters. prior_lambda and
    prior_weight are the deprecated way to set the priors of the Poisson
    measures.
    """
    priors_given = (prior_lambda is not None) or (prior_weight is not None)
    if isinstance(method, DissimilarityMeasure):
        if priors_given:
            raise ValueError(
                'Set prior_lambda and prior_weight in the Poisson or PoissonCV '
                'object passed as method, not as separate arguments.')
        return method
    if priors_given:
        warnings.warn(
            'prior_lambda and prior_weight are deprecated and will be removed in '
            'rsatoolbox 1.1; use method=Poisson(prior_lambda=..., prior_weight=...) '
            'or PoissonCV(...) instead', DeprecationWarning, stacklevel=3)
    measure_class = _MEASURES.get(method)
    if measure_class is None:
        raise ValueError(f'Unknown method: {method}')
    if measure_class in (Poisson, PoissonCV):
        priors = {}
        if prior_lambda is not None:
            priors['prior_lambda'] = prior_lambda
        if prior_weight is not None:
            priors['prior_weight'] = prior_weight
        return measure_class(**priors)
    return measure_class()


@dataclass(frozen=True)
class KernelMeasure:
    """Base class for kernel measures

    Subclasses define the name of the measure, which is the method name
    calc_rkm accepts for it; the label that RKMs computed with it carry as
    their kernel_measure; and their parameters, if any, as dataclass fields.
    """
    name: ClassVar[str]
    label: ClassVar[str]


@dataclass(frozen=True)
class InnerProduct(KernelMeasure):
    """Inner product of two patterns, summed over channels

    Not divided by the number of channels.

    Args:
        remove_mean (bool): whether to remove each pattern's mean across
            channels before taking the inner products
    """
    name: ClassVar[str] = 'inner_product'
    label: ClassVar[str] = 'inner product'
    remove_mean: bool = False


_KERNEL_MEASURES = {
    measure.name: measure
    for measure in (InnerProduct,)
}


def _resolve_kernel_method(method: str | KernelMeasure) -> KernelMeasure:
    """The kernel measure that calc_rkm's method argument asks for

    A name gives the measure with its default parameters.
    """
    if isinstance(method, KernelMeasure):
        return method
    measure_class = _KERNEL_MEASURES.get(method)
    if measure_class is None:
        raise ValueError(f'Unknown kernel method: {method}')
    return measure_class()
