"""Tests for the model map, rsatoolbox.vis.map_model_comparison
"""
from unittest import TestCase
from unittest.mock import patch
import numpy


class ModelMapTests(TestCase):

    @patch('matplotlib.pyplot.show')
    def test_map_model_comparison_no_error(self, _show):
        """The model map can be drawn for an evaluation of fixed models
        """
        import matplotlib.pyplot
        from rsatoolbox.rdm import RDMs
        from rsatoolbox.model import ModelFixed
        from rsatoolbox.inference import eval_fixed
        from rsatoolbox.vis import map_model_comparison
        rng = numpy.random.default_rng(0)
        data = RDMs(rng.random((5, 15)))
        models = []
        for i in range(3):
            models.append(ModelFixed(f'm{i}', rng.random(15)))
        result = eval_fixed(models, data, method='corr')
        map_model_comparison(result, rdms_data=data)
        matplotlib.pyplot.close('all')
