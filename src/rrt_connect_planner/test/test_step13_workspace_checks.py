#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.config_node import ConfigNode
from rrt_connect_planner.workspace_checks import (
    check_goal_workspace,
    segment_intersects_box,
    transform_segment_to_object,
)


class _Placement(object):
    def __init__(self, matrix):
        matrix = np.asarray(matrix, dtype=float).reshape(4, 4)
        self.rotation = matrix[:3, :3]
        self.translation = matrix[:3, 3]


class _FakeRobot(object):
    def __init__(self):
        self._frames = {
            "flange": np.eye(4),
            "tcp": self._translation([0.1, 0.0, 0.0]),
            "center": np.eye(4),
        }

    @staticmethod
    def _translation(xyz):
        matrix = np.eye(4)
        matrix[:3, 3] = np.asarray(xyz, dtype=float)
        return matrix

    def frame_placement(self, q, frame_name):
        return _Placement(self._frames[str(frame_name)])

    def world_frame_placement(self, q, frame_name):
        return _Placement(self._frames[str(frame_name)])


def _make_cfg():
    cfg = ConfigNode()
    cfg.robot = _FakeRobot()
    cfg.qHome = np.zeros(1)
    cfg.flangeName = "flange"
    cfg.eeName = "tcp"
    cfg.frames = ConfigNode.from_mapping({"TWorldBase": np.eye(4)})
    cfg.manufacturer = ConfigNode.from_mapping(
        {
            "workspaceCenterBody": "center",
            "maximumReach": 1.0,
            "workspaceInnerCylinderRadius": 0.2,
        }
    )
    cfg.toolCollision = ConfigNode.from_mapping({"radius": 0.01})
    return cfg


def _target(xyz):
    matrix = np.eye(4)
    matrix[:3, 3] = np.asarray(xyz, dtype=float)
    return matrix


def _obstacle(objects=None):
    node = ConfigNode()
    node.checkEnvironment = bool(objects)
    node.env = list(objects or [])
    node.fixed = ConfigNode.from_mapping({"metadata": []})
    return node


class WorkspaceCheckTests(unittest.TestCase):
    def test_slab_segment_intersection(self):
        self.assertTrue(
            segment_intersects_box(
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
            )
        )
        self.assertFalse(
            segment_intersects_box(
                [-2.0, 2.0, 0.0],
                [2.0, 2.0, 0.0],
                [0.5, 0.5, 0.5],
            )
        )

    def test_transform_segment_to_object(self):
        world_m_object = np.eye(4)
        world_m_object[:3, 3] = [1.0, 0.0, 0.0]
        transformed = transform_segment_to_object(
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            world_m_object,
        )
        np.testing.assert_allclose(
            transformed,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            atol=1.0e-12,
        )

    def test_accepts_geometric_candidate(self):
        report = check_goal_workspace(
            _make_cfg(),
            _obstacle(),
            _target([0.6, 0.0, 0.0]),
        )
        self.assertTrue(report.accepted)
        self.assertEqual(
            report.reason,
            "inside_geometric_candidate_workspace",
        )
        self.assertAlmostEqual(report.sphericalRadius, 0.5)
        self.assertAlmostEqual(report.cylindricalRadius, 0.5)

    def test_rejects_outer_sphere_and_inner_cylinder(self):
        outside = check_goal_workspace(
            _make_cfg(),
            _obstacle(),
            _target([1.2, 0.0, 0.0]),
        )
        self.assertFalse(outside.accepted)
        self.assertEqual(outside.reason, "outside_manufacturer_outer_sphere")

        inner = check_goal_workspace(
            _make_cfg(),
            _obstacle(),
            _target([0.15, 0.0, 0.0]),
        )
        self.assertFalse(inner.accepted)
        self.assertEqual(inner.reason, "inside_manufacturer_excluded_cylinder")

    def test_rejects_tool_segment_environment_intersection(self):
        box = ConfigNode.from_mapping(
            {
                "name": "tool_blocker",
                "type": "box",
                "planningSize": [0.02, 0.02, 0.02],
                "TWorldObject": _target([0.55, 0.0, 0.0]),
            }
        )
        report = check_goal_workspace(
            _make_cfg(),
            _obstacle([box]),
            _target([0.6, 0.0, 0.0]),
        )
        self.assertFalse(report.accepted)
        self.assertEqual(report.reason, "goal_tool_inside_environment_obstacle")
        self.assertEqual(report.toolObstacleName, "tool_blocker")


if __name__ == "__main__":
    unittest.main()
