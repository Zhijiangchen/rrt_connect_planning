# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.state_validity import (
    rrt_state_valid,
)


class StateValidityTest(unittest.TestCase):
    def make_obstacle(self):
        obstacle = ConfigNode()
        obstacle.nq = 2
        obstacle.qMin = np.asarray(
            [-1.0, -2.0],
            dtype=float,
        )
        obstacle.qMax = np.asarray(
            [1.0, 2.0],
            dtype=float,
        )
        obstacle.statistics = ConfigNode.from_mapping(
            {
                "stateChecks": 0,
                "edgeChecks": 0,
                "collisionChecks": 0,
            }
        )
        return obstacle

    @staticmethod
    def valid_backend(q, obstacle):
        return ConfigNode.from_mapping(
            {
                "success": True,
                "selfCollision": False,
                "environmentCollision": False,
                "safetyDistanceViolation": False,
                "minimumSelfDistance": float("inf"),
                "minimumEnvironmentDistance": float("inf"),
                "collidingSelfPairs": [],
                "collidingEnvironmentPairs": [],
                "allowedBaseContactPairsRemoved": [],
                "environmentCollisionMask": [],
            }
        )

    def test_valid_state(self):
        obstacle = self.make_obstacle()
        valid, detail = rrt_state_valid(
            [0.0, 0.0],
            obstacle,
            backend_callback=self.valid_backend,
        )
        self.assertTrue(valid)
        self.assertEqual(detail.reason, "valid")
        self.assertEqual(
            obstacle.statistics.stateChecks,
            1,
        )

    def test_dimension_mismatch(self):
        obstacle = self.make_obstacle()
        valid, detail = rrt_state_valid(
            [0.0],
            obstacle,
            backend_callback=self.valid_backend,
        )
        self.assertFalse(valid)
        self.assertTrue(detail.dimensionMismatch)

    def test_nonfinite(self):
        obstacle = self.make_obstacle()
        valid, detail = rrt_state_valid(
            [0.0, float("nan")],
            obstacle,
            backend_callback=self.valid_backend,
        )
        self.assertFalse(valid)
        self.assertTrue(
            detail.nonFiniteConfiguration
        )

    def test_joint_limit(self):
        obstacle = self.make_obstacle()
        valid, detail = rrt_state_valid(
            [1.1, 0.0],
            obstacle,
            backend_callback=self.valid_backend,
        )
        self.assertFalse(valid)
        self.assertTrue(detail.jointLimitViolation)
        np.testing.assert_array_equal(
            detail.invalidJointIndex,
            [0],
        )
        np.testing.assert_array_equal(
            detail.invalidJointNumber,
            [1],
        )

    def test_environment_collision(self):
        obstacle = self.make_obstacle()

        def backend(q, current_obstacle):
            return ConfigNode.from_mapping(
                {
                    "success": True,
                    "selfCollision": False,
                    "environmentCollision": True,
                    "safetyDistanceViolation": False,
                    "minimumSelfDistance": float("inf"),
                    "minimumEnvironmentDistance": 0.0,
                    "collidingEnvironmentPairs": [
                        ["elfin_link3", "left_box"]
                    ],
                    "allowedBaseContactPairsRemoved": [],
                    "environmentCollisionMask": [[True]],
                }
            )

        valid, detail = rrt_state_valid(
            [0.0, 0.0],
            obstacle,
            backend_callback=backend,
        )
        self.assertFalse(valid)
        self.assertEqual(
            detail.reason,
            "environment_collision",
        )


if __name__ == "__main__":
    unittest.main()
