"""Tests for calc_rdm_movie"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_almost_equal


class TestCalcRdmMovie(TestCase):

    def test_list_of_datasets(self):
        """A list of datasets gives the same RDMs as computing each dataset separately

        Each option used here changes the result: bins halves the number of time
        points, and unbalanced with a cv_descriptor crossvalidates the Euclidean
        distances, which calc_rdm doesn't. So dropping any of them would show.
        """
        from rsatoolbox.data.dataset import TemporalDataset
        from rsatoolbox.rdm.calc import calc_rdm_movie
        from rsatoolbox.rdm.rdms import concat
        rng = np.random.default_rng(0)
        datasets = [TemporalDataset(
            rng.random((8, 3, 4)),
            obs_descriptors={'stim': [0, 1, 2, 3] * 2, 'run': [0] * 4 + [1] * 4},
            time_descriptors={'time': np.arange(4)}) for _ in range(2)]
        options = dict(method='euclidean', descriptor='stim', cv_descriptor='run',
                       bins=[np.array([0, 1]), np.array([2, 3])], unbalanced=True)
        separately = concat([calc_rdm_movie(ds, **options) for ds in datasets])
        together = calc_rdm_movie(datasets, **options)
        assert_array_almost_equal(together.dissimilarities, separately.dissimilarities)
