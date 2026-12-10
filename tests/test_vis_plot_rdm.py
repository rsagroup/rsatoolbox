from unittest import TestCase
import numpy as np


class Test_rdm_plot(TestCase):
    """""
    "No Error" tests
    """

    @classmethod
    def setUpClass(cls):
        cls.rdm = _dummy_rdm()

    def setUp(self) -> None:
        import matplotlib.pyplot
        matplotlib.pyplot.close('all')
        return super().setUp()

    def test_show_rdm_no_arg_no_error(self):
        """regression test for crashes when gridlines is None (and needs to be set to []
        internally to avoid breaking mpl"""
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0])

    def test_show_rdm_panel_no_error(self):
        """A single RDM can be drawn on an axis with show_rdm_panel"""
        from rsatoolbox.vis import show_rdm_panel
        show_rdm_panel(self.rdm[0])

    def test_show_rdm_text_label_no_error(self):
        """test RDM visualisation with vanilla Matplotlib text labels."""
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0], pattern_descriptor="index")

    def test_show_rdm_icon_image_no_error(self):
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0], pattern_descriptor="image")

    def test_show_rdm_icon_image_groups_no_error(self):
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0], pattern_descriptor="image", num_pattern_groups=4)

    def test_show_rdm_icon_marker_no_error(self):
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0], pattern_descriptor="marker")

    def test_show_rdm_icon_string_no_error(self):
        from rsatoolbox.vis.rdm_plot import show_rdm
        show_rdm(self.rdm[0], pattern_descriptor="string")

    def test_contour_coords(self):
        """Helper function determines edge coordinates for a 2d mask
        """
        from rsatoolbox.vis.rdm_plot import _contour_coords
        mask = np.array([
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ])
        OFFSET = 0
        def with_offset(*args):
            return tuple([v+OFFSET for v in args])
        expected = [
            with_offset(1, 1, 2, 1),
            with_offset(2, 2, 1, 2),
            with_offset(1, 2, 1, 1),

            with_offset(2, 1, 3, 1),
            with_offset(3, 1, 3, 2),

            with_offset(2, 3, 2, 2), # 3rd pix, left side

            with_offset(3, 4, 2, 4), # pixel below that one, bottom
            with_offset(2, 4, 2, 3), # left

            with_offset(3, 2, 4, 2),
            with_offset(4, 2, 4, 3),

            with_offset(4, 3, 4, 4),
            with_offset(4, 4, 3, 4),
        ]
        actual = list(_contour_coords(mask, offset=OFFSET))
        self.assertEqual(actual, expected)


def _dummy_rdm():
    import PIL
    import matplotlib.markers
    from collections import defaultdict
    import rsatoolbox.rdm as rsr
    import rsatoolbox.vis as rsv

    rng = np.random.default_rng(0)

    markers = list(matplotlib.markers.MarkerStyle('').markers.keys())
    images = np.meshgrid(
        np.linspace(0.5, 1.0, 50), np.linspace(
            0.5, 1.0, 30), np.linspace(0.5, 1.0, 3)
    )
    images = [
        this_image * this_ind / 4.0 for this_ind in range(4) for this_image in images
    ]
    images = [PIL.Image.fromarray((255 * this_image).astype(np.uint8), "RGB")
              for this_image in images]
    names = [
        this_class + this_ex
        for this_class in ("a", "b", "c", "d")
        for this_ex in ("1", "2", "3")
    ]
    n_con = len(names)
    icons = defaultdict(list)
    for this_marker, this_image, this_name in zip(markers, images, names):
        icons["image"].append(rsv.Icon(image=this_image))
        icons["marker"].append(rsv.Icon(marker=this_marker, color=[0, 0, 0]))
        icons["string"].append(rsv.Icon(string=this_name))
        icons["text"].append(this_name)
    ROIs = ["X", "Y", "Z"]
    return rsr.concat(
        [
            rsr.RDMs(
                dissimilarities=rng.random(
                    (1, int((n_con - 1) * n_con / 2))),
                dissimilarity_measure="1-rho",
                rdm_descriptors=dict(ROI=this_roi),
                pattern_descriptors=icons,
            )
            for this_roi in ROIs
        ]
    )
