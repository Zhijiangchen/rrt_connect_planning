# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.path_validation import (
    rrt_obstacle_free,
    rrt_validate_path,
)


class DummyObstacle(ConfigNode):
    pass


def make_obstacle():
    obstacle = DummyObstacle()
    obstacle.nq = 2
    obstacle.qMin = np.asarray([-1.0, -1.0])
    obstacle.qMax = np.asarray([1.0, 1.0])
    obstacle.Weight = np.asarray([1.0, 1.0])
    obstacle.validationStep = 0.25
    obstacle.maxJointStep = 0.20
    obstacle.maxEdgeSamples = 100
    obstacle.zeroEdgeTolerance = 1.0e-12
    obstacle.statistics = ConfigNode.from_mapping(
        {
            "stateChecks": 0,
            "edgeChecks": 0,
            "collisionChecks": 0,
        }
    )

    def callback(q):
        detail = ConfigNode()
        detail.reason = "valid"
        valid = bool(q[0] <= 0.55)
        if not valid:
            detail.reason = "synthetic_collision"
        return valid, detail

    obstacle.stateValidityCallback = callback
    return obstacle


class PathValidationTest(unittest.TestCase):
    def test_free_edge(self):
        obstacle = make_obstacle()
        valid, detail = rrt_obstacle_free(
            [0.0, 0.0],
            [0.4, 0.0],
            obstacle,
        )
        self.assertTrue(valid)
        self.assertEqual(detail.reason, "free")

    def test_blocked_edge(self):
        obstacle = make_obstacle()
        valid, detail = rrt_obstacle_free(
            [0.0, 0.0],
            [0.8, 0.0],
            obstacle,
        )
        self.assertFalse(valid)
        self.assertEqual(
            detail.reason,
            "edge_not_collision_free",
        )
        self.assertGreater(
            detail.failedAlpha,
            0.0,
        )

    def test_path_validation(self):
        obstacle = make_obstacle()
        valid, report = rrt_validate_path(
            [
                [0.0, 0.0],
                [0.4, 0.0],
                [0.5, 0.1],
            ],
            obstacle,
        )
        self.assertTrue(valid)
        self.assertEqual(report.reason, "valid")
        self.assertEqual(report.checkedEdges, 2)


if __name__ == "__main__":
    unittest.main()
