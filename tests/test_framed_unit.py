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

    def test_sigmak_identity_framed(self):
        """Frame patterns have no noise: zero rows and columns, in the RDM's order

        The frame patterns are placed between the stimuli, as after reordering
        the RDM, so the zeros must follow the RDM's order.
        """
        from rsatoolbox.rdm import RDMs
        from rsatoolbox.data import sigmak_identity
        rdms = RDMs(
            dissimilarities=np.arange(6, dtype=float).reshape(1, 6),
            pattern_descriptors={'framing': ['original', 'all_z', 'original', 'all_c']}
        )
        assert_array_equal(sigmak_identity(rdms), np.diag([1, 0, 1, 0]))

    def test_sigmak_identity_not_framed(self):
        """Without frame patterns, every condition has equal, independent noise"""
        from rsatoolbox.rdm import RDMs
        from rsatoolbox.data import sigmak_identity
        rdms = RDMs(dissimilarities=np.arange(6, dtype=float).reshape(1, 6))
        assert_array_equal(sigmak_identity(rdms), np.eye(4))

    def test_sigmak_identity_framing_lost(self):
        """RDMs of framed data that lost the framing pattern descriptor

        This happens e.g. when calc_rdm combines the RDMs of a list of
        datasets. The frame patterns can't be found, so an identity matrix
        would silently treat them as noisy.
        """
        from rsatoolbox.rdm import RDMs
        from rsatoolbox.data import sigmak_identity
        rdms = RDMs(
            dissimilarities=np.arange(6, dtype=float).reshape(1, 6),
            rdm_descriptors={'frame_descriptor': ['stim']}
        )
        with self.assertRaisesRegex(ValueError, 'framing'):
            sigmak_identity(rdms)

    def test_whitened_comparison_leaves_out_frame_pair(self):
        """The distance between the two frame patterns is left out

        It has no noise, so its row of V would be zero. The result equals
        that of the same RDMs with this distance set to NaN by hand.
        """
        from rsatoolbox.rdm import RDMs, compare
        framing = {'framing': ['original', 'original', 'all_z', 'all_c']}
        rdm1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]), pattern_descriptors=framing)
        rdm2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]), pattern_descriptors=framing)
        by_hand1 = RDMs(np.array([[1., 2., 3., 4., 5., np.nan]]))
        by_hand2 = RDMs(np.array([[2., 1., 4., 3., 6., np.nan]]))
        v = np.eye(6)
        for method in ['cosine_cov', 'corr_cov']:
            assert_array_equal(compare(rdm1, rdm2, method, v=v),
                               compare(by_hand1, by_hand2, method, v=v))

    def test_unwhitened_comparison_keeps_frame_pair(self):
        """Comparisons without V use the distance between the frame patterns"""
        from rsatoolbox.rdm import RDMs, compare
        framing = {'framing': ['original', 'original', 'all_z', 'all_c']}
        rdm1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]), pattern_descriptors=framing)
        rdm2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]), pattern_descriptors=framing)
        plain1 = RDMs(np.array([[1., 2., 3., 4., 5., 6.]]))
        plain2 = RDMs(np.array([[2., 1., 4., 3., 6., 9.]]))
        assert_array_equal(compare(rdm1, rdm2, 'cosine'), compare(plain1, plain2, 'cosine'))
