#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.ros_conversions import (
    matrix_to_pose_components,
    pose_components_to_matrix,
    reorder_joint_positions,
    rpy_to_quaternion_xyzw,
    validate_trajectory_arrays,
)


class Step14NodeContractTests(unittest.TestCase):
    def test_pose_round_trip(self):
        xyz = np.asarray([0.4, -0.2, 0.9])
        quaternion = rpy_to_quaternion_xyzw(
            np.deg2rad([10.0, -30.0, 75.0])
        )
        transform = pose_components_to_matrix(xyz, quaternion)
        xyz_out, quaternion_out = matrix_to_pose_components(transform)
        np.testing.assert_allclose(xyz_out, xyz, atol=1e-12)
        transform_out = pose_components_to_matrix(xyz_out, quaternion_out)
        np.testing.assert_allclose(transform_out, transform, atol=1e-12)

    def test_joint_state_reordering(self):
        reordered = reorder_joint_positions(
            ["j3", "j1", "j2"],
            [3.0, 1.0, 2.0],
            ["j1", "j2", "j3"],
        )
        np.testing.assert_allclose(reordered, [1.0, 2.0, 3.0])

    def test_unnamed_start_state_contract(self):
        reordered = reorder_joint_positions([], [1.0, 2.0], ["j1", "j2"])
        np.testing.assert_allclose(reordered, [1.0, 2.0])
        with self.assertRaises(ValueError):
            reorder_joint_positions([], [1.0], ["j1", "j2"])

    def test_trajectory_contract(self):
        time = np.asarray([0.0, 0.01, 0.02])
        q = np.asarray([[0.0, 0.0], [0.1, 0.2], [0.2, 0.3]])
        dq = np.asarray([[0.0, 0.0], [1.0, 2.0], [0.0, 0.0]])
        ddq = np.asarray([[0.0, 0.0], [0.2, 0.3], [0.0, 0.0]])
        outputs = validate_trajectory_arrays(time, q, dq, ddq, nq=2)
        self.assertEqual(outputs[1].shape, (3, 2))

        with self.assertRaises(ValueError):
            validate_trajectory_arrays([0.0, 0.0], q[:2], dq[:2], ddq[:2])


if __name__ == "__main__":
    unittest.main()
