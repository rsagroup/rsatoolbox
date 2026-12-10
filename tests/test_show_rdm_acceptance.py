"""Acceptance tests for show_rdm with RDMs and with kernel matrices (RKMs)

The examples use three conditions with two channels and one observation each,
a = (1, 0), b = (1, 1) and c = (0, 2), so the expected values can be checked
by hand.
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestShowRdmAcceptance(TestCase):

    def tearDown(self):
        import matplotlib.pyplot
        matplotlib.pyplot.close('all')

    def test_rdm(self):
        """An RDM is drawn with its diagonal hidden, labelled with its measure

        The squared Euclidean distances per channel are a-b = 1/2, a-c = 5/2 and
        b-c = 1. The diagonal, all zeros, is masked: drawn as NaN here.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rdm
        from rsatoolbox.vis.rdm_plot import show_rdm
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rdms = calc_rdm(dataset, descriptor='conds')
        _, _, handles = show_rdm(rdms, show_colorbar='figure')
        drawn = _drawn_matrix(handles)
        assert_allclose(drawn.filled(np.nan), [
            [np.nan, 1 / 2, 5 / 2],
            [1 / 2, np.nan, 1],
            [5 / 2, 1, np.nan],
        ])
        self.assertEqual(handles[-1]['colorbar'].ax.get_title(loc='left'), 'squared euclidean')

    def test_rkm(self):
        """A kernel matrix is drawn whole, diagonal included, labelled with its measure

        Off the diagonal, a.b = 1, a.c = 0 and b.c = 2. The diagonal holds the
        squared norms 1, 2 and 4, which carry information, so nothing is masked:
        a masked cell would show as NaN here.
        """
        from rsatoolbox.data.dataset import Dataset
        from rsatoolbox.rdm.calc import calc_rkm
        from rsatoolbox.vis.rdm_plot import show_rdm
        dataset = Dataset(
            np.array([[1., 0.], [1., 1.], [0., 2.]]),
            obs_descriptors={'conds': ['a', 'b', 'c']}
        )
        rkms = calc_rkm(dataset, descriptor='conds')
        _, _, handles = show_rdm(rkms, show_colorbar='figure')
        drawn = _drawn_matrix(handles)
        assert_allclose(drawn.filled(np.nan), [
            [1, 1, 0],
            [1, 2, 2],
            [0, 2, 4],
        ])
        self.assertEqual(handles[-1]['colorbar'].ax.get_title(loc='left'), 'inner product')


def _drawn_matrix(handles: dict) -> np.ma.MaskedArray:
    """The matrix show_rdm drew, from its handles: there is one image per panel"""
    images = [panel['image'] for panel in handles.values() if 'image' in panel]
    assert len(images) == 1
    return images[0].get_array()
