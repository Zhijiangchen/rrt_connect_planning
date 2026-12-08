# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.trajectory_time_parameterization import (
    trajectory_time_parameterization,
)
from rrt_connect_planner.trajectory_time_parameterization_bspline import (
    trajectory_time_parameterization_bspline,
)
from rrt_connect_planner.trajectory_time_parameterization_polyline_safe import (
    trajectory_time_parameterization_polyline_safe,
)
from rrt_connect_planner.trajectory_time_parameterization_toppra import (
    trajectory_time_parameterization_toppra,
)


class Step10TimeParameterizationTest(unittest.TestCase):
    def make_cfg(self):
        cfg = ConfigNode()
        cfg.nq = 2
        cfg.controlPeriod = 0.01
        cfg.qdPlanMax = np.asarray([2.0, 2.0])
        cfg.qddSoftMax = np.asarray([5.0, 5.0])
        cfg.jointNames = ["j1", "j2"]
        cfg.trajectory = ConfigNode.from_mapping(
            {
                "desiredTime": 1.0,
                "maximumExecutionTime": 8.0,
                "enforceMaximumExecutionTime": True,
                "preferTOPPRA": True,
                "requireTOPPRA": False,
            }
        )
        return cfg

    def make_spline(self):
        model = ConfigNode()
        model.degree = 3
        model.knots = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
        model.controlPoints = np.asarray(
            [
                [0.0, 0.0],
                [0.30, 0.20],
                [0.70, -0.20],
                [1.00, 0.00],
            ],
            dtype=float,
        )
        return model

    def test_polyline_safe(self):
        cfg = self.make_cfg()
        path = np.asarray([[0, 0], [0.4, 0.2], [0.8, 0.0]], dtype=float)
        options = ConfigNode.from_mapping(
            {
                "desiredTime": 2.0,
                "sampleTime": 0.01,
                "velocityLimits": [2.0, 2.0],
                "accelerationLimits": [5.0, 5.0],
                "timeScaleSafetyFactor": 1.01,
            }
        )
        trajectory, report = trajectory_time_parameterization_polyline_safe(
            path, cfg, options
        )
        self.assertTrue(report.isFeasible)
        self.assertTrue(trajectory.isUniformTime)
        np.testing.assert_allclose(trajectory.q[0], path[0])
        np.testing.assert_allclose(trajectory.q[-1], path[-1])
        np.testing.assert_allclose(trajectory.dq[[0, -1]], 0.0)
        np.testing.assert_allclose(trajectory.ddq[[0, -1]], 0.0)

    def test_generic_pchip(self):
        cfg = self.make_cfg()
        obstacle = ConfigNode.from_mapping({"Weight": [1.0, 1.0]})
        path = np.asarray(
            [[0, 0], [0, 0], [0.4, 0.1], [0.8, 0.0]], dtype=float
        )
        options = ConfigNode.from_mapping(
            {
                "desiredTime": 2.0,
                "sampleTime": 0.01,
                "velocityLimits": [2.0, 2.0],
                "accelerationLimits": [5.0, 5.0],
                "checkCollision": False,
            }
        )
        trajectory, report = trajectory_time_parameterization(
            path, cfg, obstacle, options
        )
        self.assertTrue(report.isFeasible)
        self.assertEqual(report.originalPathPointCount, 4)
        self.assertEqual(report.uniquePathPointCount, 3)
        self.assertEqual(report.pathInterpolation, "pchip")
        np.testing.assert_allclose(trajectory.q[0], path[0])
        np.testing.assert_allclose(trajectory.q[-1], path[-1])

    def test_bspline_quintic_time_law(self):
        cfg = self.make_cfg()
        trajectory, report = trajectory_time_parameterization_bspline(
            self.make_spline(),
            cfg,
            ConfigNode.from_mapping(
                {
                    "desiredTime": 2.0,
                    "sampleTime": 0.01,
                    "velocityLimits": [2.0, 2.0],
                    "accelerationLimits": [5.0, 5.0],
                }
            ),
        )
        self.assertTrue(report.isFeasible)
        self.assertEqual(report.bsplineDegree, 3)
        np.testing.assert_allclose(trajectory.dq[[0, -1]], 0.0, atol=1e-12)
        np.testing.assert_allclose(trajectory.ddq[[0, -1]], 0.0, atol=1e-12)

    def test_toppra_explicit_fallback(self):
        cfg = self.make_cfg()
        trajectory, report = trajectory_time_parameterization_toppra(
            self.make_spline(),
            cfg,
            ConfigNode.from_mapping(
                {
                    "desiredTime": 2.0,
                    "sampleTime": 0.01,
                    "velocityLimits": [2.0, 2.0],
                    "accelerationLimits": [5.0, 5.0],
                    "preferTOPPRA": True,
                    "requireTOPPRA": False,
                    "maximumExecutionTime": 8.0,
                }
            ),
        )
        self.assertEqual(report.algorithm, "global_quintic_fallback_not_toppra")
        self.assertFalse(report.timeOptimal)
        self.assertIn("toppra", report.primaryTOPPRAFailure.lower())
        self.assertGreater(trajectory.time.size, 1)

    def test_toppra_required_failure(self):
        cfg = self.make_cfg()
        with self.assertRaises(RuntimeError):
            trajectory_time_parameterization_toppra(
                self.make_spline(),
                cfg,
                ConfigNode.from_mapping(
                    {
                        "desiredTime": 2.0,
                        "sampleTime": 0.01,
                        "velocityLimits": [2.0, 2.0],
                        "accelerationLimits": [5.0, 5.0],
                        "preferTOPPRA": True,
                        "requireTOPPRA": True,
                        "maximumExecutionTime": 8.0,
                    }
                ),
            )


if __name__ == "__main__":
    unittest.main()
