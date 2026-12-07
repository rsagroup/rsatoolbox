"""Unit tests for framed RSA: framing a dataset and the helpers for the
covariance of framed RDMs
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_array_equal


class TestFramedUnit(TestCase):

    def test_framing_mask(self):
        """The mask marks every distance that involves a frame pattern

        Two stimuli and the two frame patterns (all-zero and all-c). The rows
        and columns of the frame patterns are 1, the stimulus-stimulus
        distances are 0.
        """
        from rsatoolbox.rdm import RDMs
        rdms = RDMs(
            dissimilarities=np.arange(6, dtype=float).reshape(1, 6),
            pattern_descriptors={'framing': ['original', 'original', 'all_z', 'all_c']}
        )
        assert_array_equal(rdms.get_framing_mask(), [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ])

    def test_framing_mask_without_framing(self):
        """RDMs of data that were not framed have no framing pattern descriptor"""
        from rsatoolbox.rdm import RDMs
        rdms = RDMs(dissimilarities=np.arange(6, dtype=float).reshape(1, 6))
        with self.assertRaisesRegex(ValueError, 'framing'):
            rdms.get_framing_mask()
