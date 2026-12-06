"""Tests for the framed RSA workflow as a whole: from measurements to the
similarity of two framed RDMs
"""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose


class TestFramedWorkflow(TestCase):

    def test_whitened_comparison(self):
        """Two framed crossnobis RDMs compared with the whitened comparators

        Two simulated subjects share the same 6 stimulus patterns, each measured
        in 4 folds with independent noise. For each subject the data are framed
        (the all-zero and all-c patterns are added) and a crossnobis RDM is
        computed. V is computed from the frame-aware sigma_k (zero noise for the
        two frame patterns) and the first subject's RDM.

        The distance between the all-zero and all-c patterns has no noise, so its
        row of V is zero and V can't be inverted. That entry is therefore left
        out of the comparison, by setting it to NaN in both RDMs.

        The expected values were computed with this workflow. They agree to
        within 1e-5 with the whitened cosine x'W⁻¹y / sqrt(x'W⁻¹x · y'W⁻¹y),
        computed directly, where W is V without the left-out entry (for
        corr_cov, x and y are first centred).
        """
        from scipy.spatial.distance import squareform
        from rsatoolbox.data import FramedDataset
        from rsatoolbox.rdm import calc_rdm, compare, get_v
        rng = np.random.default_rng(0)
        n_stim, n_fold, n_channel = 6, 4, 20
        stim = np.repeat(np.arange(n_stim), n_fold)
        fold = np.tile(np.arange(n_fold), n_stim)
        patterns = rng.normal(size=(n_stim, n_channel)) + 1
        rdms = []
        for _ in range(2):
            measurements = (np.repeat(patterns, n_fold, axis=0)
                            + rng.normal(size=(n_stim * n_fold, n_channel)))
            ds = FramedDataset(measurements=measurements,
                               obs_descriptors={'stim': stim, 'fold': fold},
                               cond_descriptor='stim', include_all_zeros=True,
                               all_c_scale=1)
            rdms.append(calc_rdm(ds, method='crossnobis', descriptor='stim',
                                 cv_descriptor='fold'))
        rdm_a, rdm_b = rdms
        v = get_v(sigma_k=ds.get_sigmak(), rdm=rdm_a)
        # leave out the distance between the all-zero and all-c patterns
        labels = list(rdm_a.pattern_descriptors['stim'])
        i_z, i_c = labels.index('all_z'), labels.index('all_c')
        pair = np.zeros((rdm_a.n_cond, rdm_a.n_cond))
        pair[i_z, i_c] = pair[i_c, i_z] = 1
        for rdm in (rdm_a, rdm_b):
            rdm.dissimilarities[:, squareform(pair) == 1] = np.nan
        assert_allclose(compare(rdm_a, rdm_b, method='cosine_cov', v=v), 0.96702, rtol=1e-5)
        assert_allclose(compare(rdm_a, rdm_b, method='corr_cov', v=v), 0.82065, rtol=1e-5)
