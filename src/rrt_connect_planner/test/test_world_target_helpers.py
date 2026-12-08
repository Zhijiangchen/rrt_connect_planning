# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.world_target_planner import (
    build_automatic_guide_configurations,
    degree_to_method,
    joint_motion_time_lower_bound,
    prioritize_base_branches,
    select_diverse_goal_portfolio,
)


class WorldTargetHelperTest(unittest.TestCase):
    def make_cfg(self):
        cfg = ConfigNode()
        cfg.nq = 6
        cfg.qPlanMin = -np.ones(6)
        cfg.qPlanMax = np.ones(6)
        cfg.qdPlanMax = np.ones(6)
        cfg.qddSoftMax = 2.0 * np.ones(6)
        cfg.ik = ConfigNode.from_mapping(
            {
                "preferredBaseBranchChange":
                    np.deg2rad(100.0),
            }
        )
        return cfg

    def test_degree_mapping(self):
        self.assertEqual(
            degree_to_method(3),
            "cubic",
        )

    def test_motion_bound(self):
        cfg = self.make_cfg()
        value = joint_motion_time_lower_bound(
            np.zeros(6),
            0.5 * np.ones(6),
            cfg,
        )
        self.assertGreater(value, 0.0)

    def test_portfolio_and_order(self):
        cfg = self.make_cfg()
        candidates = np.asarray(
            [
                [0.1, 0, 0, 0, 0, 0],
                [0.2, 0, 0, 0, 0, 0],
                [0.9, 0, 0, 0, 0, 0],
            ],
            dtype=float,
        )

        selected, indices = (
            select_diverse_goal_portfolio(
                candidates,
                np.zeros(6),
                np.ones(6),
                2,
            )
        )
        self.assertEqual(
            selected.shape,
            (2, 6),
        )
        self.assertEqual(
            indices[0],
            0,
        )

        ordered, order = (
            prioritize_base_branches(
                candidates,
                np.zeros(6),
                cfg,
            )
        )
        self.assertEqual(
            ordered.shape,
            candidates.shape,
        )
        self.assertEqual(
            order.shape[0],
            3,
        )

    def test_guides_are_bounded(self):
        cfg = self.make_cfg()
        guides = (
            build_automatic_guide_configurations(
                np.zeros(6),
                np.asarray(
                    [[0.8, 0.4, -0.4, 0, 0, 0]]
                ),
                cfg,
            )
        )
        self.assertLessEqual(
            guides.shape[0],
            24,
        )
        self.assertTrue(
            np.all(guides <= cfg.qPlanMax)
        )
        self.assertTrue(
            np.all(guides >= cfg.qPlanMin)
        )


if __name__ == "__main__":
    unittest.main()
