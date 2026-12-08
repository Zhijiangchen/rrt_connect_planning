# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE = os.path.abspath(os.path.join(ROOT, ".."))


def read(relpath):
    with open(os.path.join(WORKSPACE, relpath), "r") as handle:
        return handle.read()


class Step15ContractTest(unittest.TestCase):

    def test_action_supports_single_and_sequence_targets(self):
        text = read("rrt_connect_msgs/action/PlanWorldTarget.action")
        self.assertIn("geometry_msgs/PoseStamped target_pose", text)
        self.assertIn("geometry_msgs/PoseStamped[] target_poses", text)
        self.assertIn("trajectory_msgs/JointTrajectory trajectory", text)
        self.assertIn("uint32 target_count", text)
        self.assertIn("uint32 failed_target_index", text)
        self.assertIn("string start_state_source", text)

    def test_production_yaml_uses_live_joint_states(self):
        text = read("rrt_connect_bringup/config/world_target_goal.yaml")
        self.assertIn("joint_names: []", text)
        self.assertIn("start_positions: []", text)
        self.assertIn("latest", text)

    def test_offline_yaml_explicitly_sends_configured_start(self):
        text = read("rrt_connect_bringup/config/world_target_goal_offline_test.yaml")
        self.assertIn("elfin_joint1", text)
        self.assertIn("start_positions: [0.0, -0.7853981633974483", text)
        self.assertIn("Offline only", text)

    def test_client_accepts_matrix_target_list(self):
        text = read("rrt_connect_bringup/scripts/send_world_target_goal.py")
        self.assertIn("def _target_matrices", text)
        self.assertIn("goal.target_poses.append", text)
        self.assertIn("Production default: leave empty", text)

    def test_server_reads_joint_states_by_default_and_plans_sequence(self):
        text = read("rrt_connect_planner/scripts/rrt_connect_action_server.py")
        self.assertIn("latest %s", text)
        self.assertIn("def _plan_continuous_targets", text)
        self.assertIn("rrt_validate_path", text)
        self.assertIn("start_source", text)

    def test_integration_tests_still_use_configured_start(self):
        for relpath in [
            "rrt_connect_planner/scripts/integration_tests/test_goal_workspace_feasibility.py",
            "rrt_connect_planner/scripts/integration_tests/test_single_world_target_trajectory.py",
            "rrt_connect_planner/scripts/integration_tests/test_continuous_world_targets.py",
        ]:
            self.assertIn("cfg.qPlanningStart", read(relpath))


if __name__ == "__main__":
    unittest.main()
