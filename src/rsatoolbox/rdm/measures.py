"""Dissimilarity measures with parameters

Pass one of these objects as the method of calc_rdm to set the parameters of
the measure, e.g. calc_rdm(dataset, method=Minkowski(degree=1)). Passing the
name of the measure instead, e.g. method='minkowski', uses the default
parameters.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar, Optional, Tuple, Union
import warnings


@dataclass(frozen=True)
class DissimilarityMeasure:
    """Base class for dissimilarity measures that have parameters

    Subclasses define the name of the measure, which is also the method name
    calc_rdm accepts for it, and the parameters as dataclass fields.
    """
    name: ClassVar[str]


@dataclass(frozen=True)
class Minkowski(DissimilarityMeasure):
    """Minkowski distance: the sum over channels of |x - y| ** degree,
    by default followed by the root of that degree

    Args:
        degree (float): the exponent; 1 gives the city-block distance,
            2 the Euclidean distance (not divided by the number of channels)
        root (bool): whether to take the root of the sum
    """
    name: ClassVar[str] = 'minkowski'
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
    prior_lambda: float = 1.0
    prior_weight: float = 0.1


_MEASURES = {measure.name: measure for measure in (Minkowski, Poisson, PoissonCV)}


def _resolve_method(
        method: Union[str, DissimilarityMeasure],
        prior_lambda: Optional[float] = None,
        prior_weight: Optional[float] = None,
        ) -> Tuple[str, Optional[DissimilarityMeasure]]:
    """Name and parameters of the measure that calc_rdm's method argument asks for

    A measure name that has parameters gives its object with the defaults.
    prior_lambda and prior_weight are the deprecated way to set the priors of
    the Poisson measures.

    Returns:
        the name of the measure, and its DissimilarityMeasure if it has
        parameters (otherwise None)
    """
    priors_given = (prior_lambda is not None) or (prior_weight is not None)
    if isinstance(method, DissimilarityMeasure):
        if priors_given:
            raise ValueError(
                'Set prior_lambda and prior_weight in the Poisson or PoissonCV '
                'object passed as method, not as separate arguments.')
        return method.name, method
    if priors_given:
        warnings.warn(
            'prior_lambda and prior_weight are deprecated; pass '
            'method=Poisson(prior_lambda=..., prior_weight=...) or PoissonCV(...) '
            'instead.', DeprecationWarning, stacklevel=3)
    measure_class = _MEASURES.get(method)
    if measure_class is None:
        return method, None
    if measure_class in (Poisson, PoissonCV):
        priors = {}
        if prior_lambda is not None:
            priors['prior_lambda'] = prior_lambda
        if prior_weight is not None:
            priors['prior_weight'] = prior_weight
        return method, measure_class(**priors)
    return method, measure_class()
