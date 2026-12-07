"""Tests for displaying point-cloud samples without changing their contents."""
import unittest
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data_collection.data_loader_vis import DatasetViewer


class PointCloudViewerTest(unittest.TestCase):
    def test_point_cloud_history_and_navigation(self):
        clouds = np.array([
            [[1, 0, 0, .1, .2, .3], [0, 1, 0, .4, .5, .6]],
            [[0, 0, 1, .7, .8, .9], [1, 1, 0, 1., 1.1, 1.2]],
        ], dtype=np.float32)

        class Dataset:
            config = SimpleNamespace(observations={
                'point_cloud': SimpleNamespace(modality_type='POINT_CLOUD', horizon=2, dss=2)
            }, actions={})

            def __len__(self):
                return 2

            def __getitem__(self, index):
                return {'obs': {'point_cloud': clouds}, 'actions': {},
                        'episode': 'episode', 'anchor_index': index}

        viewer = DatasetViewer(Dataset(), 0)
        try:
            axis = viewer._point_cloud_axes['point_cloud']
            xyz = np.stack(axis.collections[0]._offsets3d, axis=1)
            np.testing.assert_allclose(xyz, clouds[-1, :, 3:6])
            np.testing.assert_allclose(axis.collections[0].get_facecolors()[:, :3], clouds[-1, :, :3])
            self.assertIn('frame 2/2', axis.get_title())
            axis.view_init(elev=45, azim=20)
            axis.set_xlim3d(.1, .5)
            axis.set_ylim3d(.2, .6)
            axis.set_zlim3d(.3, .7)
            viewer._on_scroll(SimpleNamespace(inaxes=axis, button='up'))
            limits = (axis.get_xlim3d(), axis.get_ylim3d(), axis.get_zlim3d())
            viewer._on_key_press(SimpleNamespace(key='['))
            axis = viewer._point_cloud_axes['point_cloud']
            np.testing.assert_allclose(np.stack(axis.collections[0]._offsets3d, axis=1), clouds[0, :, 3:6])
            self.assertEqual((axis.elev, axis.azim), (45, 20))
            self.assertEqual((axis.get_xlim3d(), axis.get_ylim3d(), axis.get_zlim3d()), limits)
            viewer._on_key_press(SimpleNamespace(key='right'))
            self.assertEqual(viewer.index, 1)
            self.assertEqual(viewer._point_cloud_axes['point_cloud'].azim, 20)
            viewer._on_key_press(SimpleNamespace(key=']'))
            self.assertEqual(viewer.point_cloud_step, -1)
        finally:
            plt.close(viewer.figure)


if __name__ == '__main__':
    unittest.main()
