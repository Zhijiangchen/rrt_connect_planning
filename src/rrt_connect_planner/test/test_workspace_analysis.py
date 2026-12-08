# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.workspace_analysis import (
    assess_harvest_workspace_prior,
)


class DummyRobot(object):
    def world_frame_placement(
        self,
        q,
        frame_name,
    ):
        placement = ConfigNode()
        placement.translation = np.asarray(
            [0.0, 0.0, 0.4],
            dtype=float,
        )
        return placement


class WorkspacePriorTest(unittest.TestCase):
    def make_cfg(self):
        cfg = ConfigNode()
        cfg.nq = 6
        cfg.qHome = np.zeros(6)
        cfg.qPlanningStart = np.zeros(6)
        cfg.robot = DummyRobot()
        cfg.frames = ConfigNode.from_mapping(
            {
                "baseXYZWorld": [0.0, 0.0, 0.0],
                "TWorldBase": np.eye(4),
            }
        )
        cfg.manufacturer = ConfigNode.from_mapping(
            {
                "workspaceCenterBody": "link1",
                "workspaceInnerCylinderRadius": 0.1,
                "maximumReach": 1.0,
            }
        )
        cfg.ik = ConfigNode.from_mapping(
            {
                "positionOnlyReserveTime": 0.1,
                "numericReserveTime": 0.1,
            }
        )
        cfg.environment = ConfigNode()
        cfg.environment.harvestRegion = (
            ConfigNode.from_mapping(
                {
                    "size": [0.2, 0.2, 0.2],
                    "xyz": [0.5, 0.0, 0.5],
                    "rpy": [0.0, 0.0, 0.0],
                    "priorCheck": {
                        "gridSize": [2, 2, 2],
                        "targetRPYWorld": [
                            -1.5707963267948966,
                            0.0,
                            0.0,
                        ],
                        "ikTimePerPoint": 0.4,
                        "ikSeedCount": 4,
                        "placementMargin": 0.05,
                    },
                }
            )
        )
        return cfg

    @staticmethod
    def workspace_checker(
        cfg,
        obstacle,
        target,
    ):
        report = ConfigNode()
        report.accepted = True
        report.reason = "accepted"
        return report

    @staticmethod
    def ik_solver(cfg, target, options):
        result = ConfigNode()
        result.success = True
        result.reason = "success"
        return np.zeros(6), result

    def test_prior_all_reachable(self):
        cfg = self.make_cfg()
        obstacle = ConfigNode()

        report = assess_harvest_workspace_prior(
            cfg,
            obstacle,
            workspace_checker=self.workspace_checker,
            ik_solver=self.ik_solver,
        )

        self.assertEqual(
            report.numberOfSamples,
            8,
        )
        self.assertTrue(
            report.allRegionPriorReachable
        )
        self.assertAlmostEqual(
            report.geometryCoverage,
            1.0,
        )
        self.assertAlmostEqual(
            report.boundedIKCoverage,
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
