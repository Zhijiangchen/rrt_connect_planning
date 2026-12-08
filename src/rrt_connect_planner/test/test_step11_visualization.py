# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import unittest

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.visualization.common import (
    box_vertices,
    densify_joint_path,
    format_joint_angle_text,
    validate_plot_limits,
)
from rrt_connect_planner.visualization.show_harvest_workspace import (
    show_harvest_workspace,
)


class VisualizationHelperTest(unittest.TestCase):
    def test_densify_joint_path(self):
        path = np.asarray([[0.0, 0.0], [0.3, -0.1]])
        dense = densify_joint_path(path, 0.1)
        self.assertTrue(np.allclose(dense[0], path[0]))
        self.assertTrue(np.allclose(dense[-1], path[-1]))
        self.assertLessEqual(np.max(np.abs(np.diff(dense, axis=0))), 0.1 + 1e-12)

    def test_box_vertices_transform(self):
        transform = np.eye(4)
        transform[:3, 3] = [1.0, 2.0, 3.0]
        vertices = box_vertices([2.0, 4.0, 6.0], transform)
        self.assertTrue(np.allclose(np.mean(vertices, axis=0), [1.0, 2.0, 3.0]))
        self.assertTrue(np.allclose(np.ptp(vertices, axis=0), [2.0, 4.0, 6.0]))

    def test_harvest_workspace_artist(self):
        import matplotlib.pyplot as plt
        cfg = ConfigNode.from_mapping({
            "environment": {
                "harvestRegion": {
                    "enabled": True,
                    "name": "harvest_workspace",
                    "size": [0.3, 0.4, 0.75],
                    "xyz": [0.35, -0.3, 0.425],
                    "rpy": [0.0, 0.0, 0.0],
                    "color": [0.15, 0.85, 0.45],
                    "faceAlpha": 0.16,
                    "edgeAlpha": 0.65,
                }
            }
        })
        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        handle = show_harvest_workspace(ax, cfg)
        self.assertIsNotNone(handle)
        plt.close(figure)

    def test_format_and_limits(self):
        text = format_joint_angle_text([0.0, np.pi / 2.0])
        self.assertIn("q2", text)
        limits = validate_plot_limits([[0, 1], [-1, 1], [0, 2]])
        self.assertEqual(limits.shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
