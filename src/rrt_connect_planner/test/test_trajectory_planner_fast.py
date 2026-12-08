# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest
import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.trajectory_planner_fast import (
    align_timed_trajectory_to_control_grid,
    normalize_trajectory_output,
)


class FastTrajectoryHelperTest(unittest.TestCase):
    def test_normalize_transposed(self):
        cfg = ConfigNode.from_mapping({'nq':2,'jointNames':['j1','j2']})
        control = ConfigNode.from_mapping({
            'time':[0.0,0.1,0.2],
            'q':[[0.0,0.1,0.2],[0.0,-0.1,-0.2]],
            'dq':[[0.0,1.0,0.0],[0.0,-1.0,0.0]],
            'ddq':[[0.0,0.0,0.0],[0.0,0.0,0.0]],
        })
        trajectory = normalize_trajectory_output(control,cfg,0.1)
        self.assertEqual(trajectory.q.shape,(3,2))

    def test_grid_alignment(self):
        trajectory = ConfigNode.from_mapping({
            'time':np.asarray([0.0,0.15,0.30]),
            'velocity':np.ones((3,2)),
            'acceleration':np.ones((3,2)),
        })
        report = ConfigNode.from_mapping({
            'actualTime':0.30,
            'maximumVelocityRatio':0.5,
            'maximumAccelerationRatio':0.4,
        })
        trajectory, report = align_timed_trajectory_to_control_grid(
            trajectory,report,0.1,1.001)
        self.assertAlmostEqual(report.actualTime,0.3)
        self.assertTrue(report.controlGridAligned)


if __name__ == '__main__':
    unittest.main()
