#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Result object definition."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Dict, IO, List, Optional, Tuple, Union
import numpy as np
import scipy.stats
import rsatoolbox.model
from rsatoolbox.io.hdf5 import read_dict_hdf5, write_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl, write_dict_pkl
from rsatoolbox.util.file_io import remove_file
from rsatoolbox.util.inference_util import extract_variances
from rsatoolbox.util.inference_util import all_tests, pair_tests, nc_tests, zero_tests
if TYPE_CHECKING:
    from rsatoolbox.model.model import Model


class Result:
    """Result class storing results for a set of models.

    Stores the models, the results matrix and the noise ceiling.

    Args:
        models (Union[Model, List[Model]]): the evaluated models.
        evaluations (np.ndarray): evaluations of the models over
            bootstrap/crossvalidation.
            format: bootstrap_samples x models x crossval & others
            such that np.mean(evaluations[i,j]) is a valid evaluation for the
            jth model on the ith bootstrap-sample.
        method (str): the evaluation method.
        cv_method (str): crossvalidation specification.
        noise_ceiling (np.ndarray): noise ceiling such that
            np.mean(noise_ceiling[0]) is the lower bound and
            np.mean(noise_ceiling[1]) is the higher one.
        variances (np.ndarray, optional): (co-)variance estimates for the
            model evaluations (and optionally the noise ceiling).
            Default is None.
        dof (int, optional): degrees of freedom for t-tests. Default is 1.
        fitter (Any, optional): fitting function(s) used for the models.
            Default is None.
        n_rdm (int, optional): number of rdms in the bootstrap.
            Default is None.
        n_pattern (int, optional): number of patterns in the bootstrap.
            Default is None.

    Attributes:
        models (List[Model]): the evaluated models.
        n_model (int): number of models.
        evaluations (np.ndarray): evaluations of the models.
        method (str): the evaluation method.
        cv_method (str): crossvalidation specification.
        noise_ceiling (np.ndarray): the noise ceiling.
        variances (Optional[np.ndarray]): the variance estimates.
        dof (int): degrees of freedom.
        fitter (Any): fitting function(s) used.
        n_bootstraps (int): number of bootstrap samples.
        n_rdm (Optional[int]): number of rdms.
        n_pattern (Optional[int]): number of patterns.
        model_var (Optional[np.ndarray]): variances of the model evaluations.
        diff_var (Optional[np.ndarray]): variances of the pairwise
            model differences.
        noise_ceil_var (Optional[np.ndarray]): variances of the differences
            to the noise ceiling.
    """

    def __init__(self, models: Union[Model, List[Model]],
                 evaluations: np.ndarray, method: str, cv_method: str,
                 noise_ceiling: np.ndarray,
                 variances: Optional[np.ndarray] = None, dof: int = 1,
                 fitter: Any = None, n_rdm: Optional[int] = None,
                 n_pattern: Optional[int] = None) -> None:
        if isinstance(models, rsatoolbox.model.Model):
            models = [models]
        assert len(models) == evaluations.shape[1], 'evaluations shape does' \
            + 'not match number of models'
        self.models = models
        self.n_model = len(models)
        self.evaluations = np.array(evaluations)
        self.method = method
        self.cv_method = cv_method
        self.noise_ceiling = np.array(noise_ceiling)
        self.variances = variances
        self.dof = dof
        self.fitter = fitter
        self.n_bootstraps = evaluations.shape[0]
        self.n_rdm = n_rdm
        self.n_pattern = n_pattern
        if variances is not None:
            # if the variances only refer to the models this should have the
            # same number of entries as the models list.
            if variances.ndim == 0:
                nc_included = False
            else:
                nc_included = variances.shape[-1] != len(models)
            self.model_var, self.diff_var, self.noise_ceil_var = \
                extract_variances(variances, nc_included, n_rdm, n_pattern)
        else:
            self.model_var = None
            self.diff_var = None
            self.noise_ceil_var = None

    def __repr__(self) -> str:
        """Defines the string which is printed for the object."""
        return (f'rsatoolbox.inference.Result\n'
                f'containing evaluations for {self.n_model} models\n'
                f'evaluated using {self.cv_method} of {self.method}'
                )

    def __str__(self) -> str:
        """Defines the output of print."""
        return self.summary()

    def summary(self, test_type: str = 't-test') -> str:
        """Human readable summary of the results.

        Args:
            test_type (str, optional): What kind of tests to run.
                See rsatoolbox.util.inference_util.all_tests for options.
                Default is 't-test'.

        Returns:
            str: the summary as a table.
        """
        summary = f'Results for running {self.cv_method} evaluation for {self.method} '
        summary += f'on {self.n_model} models:\n\n'
        name_length = max([max(len(m.name) for m in self.models) + 1, 6])
        means = self.get_means()
        sems = self.get_sem()
        if means is None:
            means = np.nan * np.ones(self.n_model)
        if sems is None:
            sems = np.nan * np.ones(self.n_model)
        try:
            p_zero = self.test_zero(test_type=test_type)
            p_noise = self.test_noise(test_type=test_type)
        except ValueError:
            p_zero = np.nan * np.ones(self.n_model)
            p_noise = np.nan * np.ones(self.n_model)
        # header of the results table
        summary += 'Model' + (' ' * (name_length - 5))
        summary += '|   Eval ± SEM   |'
        summary += ' p (against 0) |'
        summary += ' p (against NC) |\n'
        summary += '-' * (name_length + 51)
        summary += '\n'
        for i, m in enumerate(self.models):
            summary += m.name + (' ' * (name_length - len(m.name)))
            summary += f'| {means[i]: 5.3f} ± {sems[i]:4.3f} |'
            if p_zero[i] < 0.001:
                summary += '      < 0.001  |'
            else:
                summary += f'{p_zero[i]:>13.3f}  |'
            if p_noise[i] < 0.001:
                summary += '       < 0.001  |'
            else:
                summary += f'{p_noise[i]:>14.3f}  |'
            summary += '\n'
        summary += '\n'
        if self.cv_method == 'crossvalidation':
            summary += 'No p-values available as crossvalidation provides no variance estimate'
        elif test_type == 't-test':
            summary += 'p-values are based on uncorrected t-tests'
        elif test_type == 'bootstrap':
            summary += 'p-values are based on percentiles of the bootstrap samples'
        elif test_type == 'ranksum':
            summary += 'p-values are based on ranksum tests'
        return summary

    def save(self, filename: Union[str, IO], file_type: str = 'hdf5',
             overwrite: bool = False) -> None:
        """Saves the results into a file.

        Args:
            filename (Union[str, IO]): path to the file [or opened file].
            file_type (str, optional): Type of file to create:
                'hdf5' (hdf5 file) or 'pkl' (pickle file). Default is 'hdf5'.
            overwrite (bool, optional): overwrites file if it already exists.
                Default is False.
        """
        result_dict = self.to_dict()
        if overwrite:
            remove_file(filename)
        if file_type == 'hdf5':
            write_dict_hdf5(filename, result_dict)
        elif file_type == 'pkl':
            write_dict_pkl(filename, result_dict)

    def to_dict(self) -> Dict:
        """Converts the Result object into a dict, which can be used for saving.

        Returns:
            Dict: A dictionary with all the information needed to regenerate
            the object.
        """
        result_dict = {}
        result_dict['evaluations'] = self.evaluations
        result_dict['dof'] = self.dof
        result_dict['variances'] = self.variances
        result_dict['noise_ceiling'] = self.noise_ceiling
        result_dict['method'] = self.method
        result_dict['cv_method'] = self.cv_method
        result_dict['n_rdm'] = self.n_rdm
        result_dict['n_pattern'] = self.n_pattern
        result_dict['models'] = {}
        for i_model in range(len(self.models)):
            key = 'model_%d' % i_model
            result_dict['models'][key] = self.models[i_model].to_dict()
        return result_dict

    def test_all(self, test_type: str = 't-test'
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns all p-values: p_pairwise, p_zero & p_noise.

        Args:
            test_type (str, optional): What kind of tests to run.
                See rsatoolbox.util.inference_util.all_tests for options.
                Default is 't-test'.

        Returns:
            tuple: (p_pairwise, p_zero, p_noise)
                p_pairwise (np.ndarray): p-values for the pairwise model
                comparisons.
                p_zero (np.ndarray): p-values for the tests against 0.
                p_noise (np.ndarray): p-values for the tests against the
                noise ceiling.
        """
        p_pairwise, p_zero, p_noise = all_tests(
            self.evaluations, self.noise_ceiling, test_type,
            model_var=self.model_var, diff_var=self.diff_var,
            noise_ceil_var=self.noise_ceil_var, dof=self.dof)
        return p_pairwise, p_zero, p_noise

    def test_pairwise(self, test_type: str = 't-test') -> np.ndarray:
        """Returns the pairwise test p-values.

        Args:
            test_type (str, optional): What kind of tests to run.
                Default is 't-test'.

        Returns:
            np.ndarray: n_model x n_model matrix of p-values.
        """
        return pair_tests(self.evaluations, test_type, self.diff_var, self.dof)

    def test_zero(self, test_type: str = 't-test') -> np.ndarray:
        """Returns the p-values for the tests against 0.

        Args:
            test_type (str, optional): What kind of tests to run.
                Default is 't-test'.

        Returns:
            np.ndarray: p-values per model.
        """
        return zero_tests(self.evaluations, test_type, self.model_var, self.dof)

    def test_noise(self, test_type: str = 't-test') -> np.ndarray:
        """Returns the p-values for the tests against the noise ceiling.

        Args:
            test_type (str, optional): What kind of tests to run.
                Default is 't-test'.

        Returns:
            np.ndarray: p-values per model.
        """
        return nc_tests(self.evaluations, self.noise_ceiling,
                        test_type, self.noise_ceil_var, self.dof)

    def get_means(self) -> np.ndarray:
        """Returns the mean evaluations per model.

        Returns:
            np.ndarray: mean evaluation per model.
        """
        if self.cv_method == 'fixed':
            perf = np.mean(self.evaluations, axis=0)
            perf = np.nanmean(perf, axis=-1)
        elif self.cv_method == 'crossvalidation':
            perf = np.mean(self.evaluations, axis=0)
            perf = np.nanmean(perf, axis=-1)
        else:
            perf = self.evaluations
            while len(perf.shape) > 2:
                perf = np.nanmean(perf, axis=-1)
            perf = perf[~np.isnan(perf[:, 0])]
            perf = np.mean(perf, axis=0)
        return perf

    def get_sem(self) -> Optional[np.ndarray]:
        """Returns the SEM of the evaluation per model.

        Returns:
            Optional[np.ndarray]: SEM per model, None if no variance estimate
            is available.
        """
        if self.model_var is None:
            return None
        return np.sqrt(np.maximum(self.model_var, 0))

    def get_ci(self, ci_percent: float,
               test_type: str = 't-test') -> List[np.ndarray]:
        """Returns confidence intervals for the evaluations.

        Args:
            ci_percent (float): confidence level as a fraction, e.g. 0.95.
            test_type (str, optional): 'bootstrap' for percentile intervals
                of the bootstrap samples, otherwise intervals based on the
                t-distribution are computed. Default is 't-test'.

        Returns:
            List[np.ndarray]: [lower bounds, upper bounds] per model.
        """
        prop_cut = (1 - ci_percent) / 2
        if test_type == 'bootstrap':
            perf = self.evaluations
            while len(perf.shape) > 2:
                perf = np.nanmean(perf, axis=-1)
            framed_evals = np.concatenate(
                (np.tile(np.array(([-np.inf], [np.inf])),
                         (1, self.n_model)),
                 perf),
                axis=0)
            ci = [np.quantile(framed_evals, prop_cut, axis=0),
                  np.quantile(framed_evals, 1 - prop_cut, axis=0)]
        else:
            tdist = scipy.stats.t
            std_eval = self.get_sem()
            means = self.get_means()
            ci = [means + std_eval * tdist.ppf(prop_cut, self.dof),
                  means - std_eval * tdist.ppf(prop_cut, self.dof)]
        return ci

    def get_errorbars(self, eb_type: str = 'sem', test_type: str = 't-test'
                      ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns errorbars for the model evaluations.

        Args:
            eb_type (str, optional): 'sem' for standard errors or 'ci' for
                95% confidence intervals; 'ciXX' gives XX% confidence
                intervals. Default is 'sem'.
            test_type (str, optional): test type used for confidence
                intervals, see get_ci. Default is 't-test'.

        Returns:
            tuple: (errorbar_low, errorbar_high)
                errorbar_low (np.ndarray): lower errorbar lengths per model.
                errorbar_high (np.ndarray): upper errorbar lengths per model.

        Raises:
            ValueError: when there are too few bootstrap samples for the
                requested confidence interval.
        """
        if eb_type.lower() == 'sem':
            errorbar_low = self.get_sem()
            errorbar_high = errorbar_low
        elif eb_type[0:2].lower() == 'ci':
            if len(eb_type) == 2:
                ci_percent = 0.95
            else:
                ci_percent = float(eb_type[2:]) / 100
            ci = self.get_ci(ci_percent, test_type)
            means = self.get_means()
            errorbar_low = means - ci[0]
            errorbar_high = ci[1] - means
            limits = np.concatenate((errorbar_low, errorbar_high))
            if np.isnan(limits).any() or (abs(limits) == np.inf).any():
                raise ValueError(
                    'plot_model_comparison: Too few bootstrap samples for ' +
                    'the requested confidence interval: ' + eb_type + '.')
        return (errorbar_low, errorbar_high)

    def get_model_var(self) -> Optional[np.ndarray]:
        """Returns the variance of the evaluation per model.

        Returns:
            Optional[np.ndarray]: variance per model.
        """
        return self.model_var

    def get_noise_ceil(self) -> np.ndarray:
        """Returns the noise ceiling for the model evaluations.

        Returns:
            np.ndarray: the noise ceiling.
        """
        return self.noise_ceiling


def load_results(filename: Union[str, IO],
                 file_type: Optional[str] = None) -> Result:
    """Loads a Result object from disc.

    Args:
        filename (Union[str, IO]): path to the file location
            [or opened file].
        file_type (str, optional): 'hdf5' or 'pkl'. Default is None, in
            which case the type is inferred from the file ending.

    Returns:
        Result: the loaded Result object.

    Raises:
        ValueError: when the file type is not understood.
    """
    if file_type is None:
        if isinstance(filename, str):
            if filename[-4:] == '.pkl':
                file_type = 'pkl'
            elif filename[-3:] == '.h5' or filename[-4:] == 'hdf5':
                file_type = 'hdf5'
    if file_type == 'hdf5':
        data_dict = read_dict_hdf5(filename)
    elif file_type == 'pkl':
        data_dict = read_dict_pkl(filename)
    else:
        raise ValueError('filetype not understood')
    return result_from_dict(data_dict)


def result_from_dict(result_dict: Dict) -> Result:
    """Recreate Result object from dictionary.

    Args:
        result_dict (Dict): dictionary to regenerate.

    Returns:
        Result: the recreated object.
    """
    if 'variances' in result_dict.keys():
        variances = result_dict['variances']
    else:
        variances = None
    if 'dof' in result_dict.keys():
        dof = result_dict['dof']
    else:
        dof = None
    evaluations = result_dict['evaluations']
    method = result_dict['method']
    cv_method = result_dict['cv_method']
    noise_ceiling = result_dict['noise_ceiling']
    models = [None] * len(result_dict['models'])
    for i_model in range(len(result_dict['models'])):
        key = 'model_%d' % i_model
        models[i_model] = rsatoolbox.model.model_from_dict(
            result_dict['models'][key])
    n_rdm = result_dict['n_rdm']
    n_pattern = result_dict['n_pattern']
    return Result(models, evaluations, method, cv_method, noise_ceiling,
                  variances=variances, dof=dof, n_rdm=n_rdm, n_pattern=n_pattern)
