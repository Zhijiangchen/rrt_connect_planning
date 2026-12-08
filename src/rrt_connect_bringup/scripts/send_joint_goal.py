#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import actionlib
import rospy

from rrt_connect_msgs.msg import (
    PlanJointPathAction,
    PlanJointPathGoal,
)


def feedback_callback(feedback):
    rospy.loginfo(
        "iteration=%d, start_nodes=%d, goal_nodes=%d, distance=%.6f",
        feedback.iteration,
        feedback.start_tree_nodes,
        feedback.goal_tree_nodes,
        feedback.closest_tree_distance,
    )


def main():
    rospy.init_node("send_rrt_connect_goal")

    action_name = rospy.get_param(
        "~action_name", "/rrt_connect/plan"
    )
    joint_names = rospy.get_param("~joint_names")
    start_positions = rospy.get_param("~start_positions")
    goal_positions = rospy.get_param("~goal_positions")
    allowed_planning_time = rospy.get_param(
        "~allowed_planning_time", 5.0
    )
    random_seed = rospy.get_param("~random_seed", 1)
    simplify = rospy.get_param("~simplify", True)

    client = actionlib.SimpleActionClient(
        action_name,
        PlanJointPathAction,
    )

    rospy.loginfo("Waiting for action server: %s", action_name)
    if not client.wait_for_server(rospy.Duration(30.0)):
        rospy.logerr("Action server was not found.")
        return

    goal = PlanJointPathGoal()
    goal.start_state.name = list(joint_names)
    goal.start_state.position = list(start_positions)
    goal.goal_state.name = list(joint_names)
    goal.goal_state.position = list(goal_positions)
    goal.allowed_planning_time = float(allowed_planning_time)
    goal.random_seed = int(random_seed)
    goal.simplify = bool(simplify)

    client.send_goal(goal, feedback_cb=feedback_callback)
    client.wait_for_result()

    result = client.get_result()
    if result is None:
        rospy.logerr("No result was received.")
        return

    rospy.loginfo(
        "success=%s, code=%d, message=%s, points=%d, time=%.6f s",
        str(result.success),
        result.error_code,
        result.message,
        len(result.trajectory.points),
        result.planning_time,
    )


if __name__ == "__main__":
    main()
