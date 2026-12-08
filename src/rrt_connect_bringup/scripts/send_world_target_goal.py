#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Example client for the single-node world gripper-TCP planner.

Production default: do not send a start_state; the server reads the latest
/joint_states.  Offline tests may explicitly fill start_positions in the YAML.

The same client accepts either one TCP target:
  target_xyz_world: [0.5, 0.0, 0.35]
  target_rpy_deg: [0.0, 90.0, 0.0]

or a target sequence:
  target_xyz_world: [[0.2,0.1,0.45], [0.3,-0.1,0.45]]
  target_rpy_deg: [-90.0, 0.0, 0.0]
"""
from __future__ import absolute_import, division, print_function

import os

import actionlib
import numpy as np
import rospy

from rrt_connect_msgs.msg import (
    PlanWorldTargetAction,
    PlanWorldTargetGoal,
)
from rrt_connect_planner.ros_conversions import rpy_to_quaternion_xyzw


def _as_matrix(value, name, columns):
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        if array.size != columns:
            raise ValueError("{} must contain {} values.".format(name, columns))
        array = array.reshape(1, columns)
    elif array.ndim == 2:
        if array.shape[1] != columns:
            raise ValueError("{} must have {} columns.".format(name, columns))
    else:
        raise ValueError("{} must be a vector or a 2-D matrix.".format(name))
    if not np.all(np.isfinite(array)):
        raise ValueError("{} contains NaN or Inf.".format(name))
    return array


def _target_matrices(target_xyz_value, target_rpy_value):
    xyz = _as_matrix(target_xyz_value, "target_xyz_world", 3)
    rpy_deg = _as_matrix(target_rpy_value, "target_rpy_deg", 3)
    if rpy_deg.shape[0] == 1 and xyz.shape[0] > 1:
        rpy_deg = np.repeat(rpy_deg, xyz.shape[0], axis=0)
    if rpy_deg.shape[0] != xyz.shape[0]:
        raise ValueError(
            "target_rpy_deg must be one RPY row or one row per target."
        )
    return xyz, np.deg2rad(rpy_deg)


def _make_pose(frame_id, xyz, rpy_rad):
    from geometry_msgs.msg import PoseStamped

    xyz = np.asarray(xyz, dtype=float).reshape(3)
    quaternion = rpy_to_quaternion_xyzw(rpy_rad)
    pose_stamped = PoseStamped()
    pose_stamped.header.frame_id = str(frame_id)
    pose_stamped.header.stamp = rospy.Time.now()
    pose_stamped.pose.position.x = float(xyz[0])
    pose_stamped.pose.position.y = float(xyz[1])
    pose_stamped.pose.position.z = float(xyz[2])
    pose_stamped.pose.orientation.x = float(quaternion[0])
    pose_stamped.pose.orientation.y = float(quaternion[1])
    pose_stamped.pose.orientation.z = float(quaternion[2])
    pose_stamped.pose.orientation.w = float(quaternion[3])
    return pose_stamped


def _set_pose(pose_stamped, frame_id, xyz, rpy_rad):
    pose = _make_pose(frame_id, xyz, rpy_rad)
    pose_stamped.header = pose.header
    pose_stamped.pose = pose.pose


def _feedback(feedback):
    rospy.loginfo(
        "stage=%s progress=%.1f%% detail=%s",
        feedback.stage,
        100.0 * float(feedback.progress),
        feedback.detail,
    )


def _trajectory_arrays(trajectory):
    number_of_points = len(trajectory.points)
    number_of_joints = len(trajectory.joint_names)
    time_values = np.zeros(number_of_points, dtype=float)
    q = np.zeros((number_of_points, number_of_joints), dtype=float)
    dq = np.zeros_like(q)
    ddq = np.zeros_like(q)

    for index, point in enumerate(trajectory.points):
        time_values[index] = point.time_from_start.to_sec()
        q[index, :] = np.asarray(point.positions, dtype=float)
        dq[index, :] = np.asarray(point.velocities, dtype=float)
        ddq[index, :] = np.asarray(point.accelerations, dtype=float)

    return time_values, q, dq, ddq


def _save_output(file_path, trajectory, result):
    file_path = os.path.abspath(os.path.expanduser(str(file_path)))
    folder = os.path.dirname(file_path)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)

    time_values, q, dq, ddq = _trajectory_arrays(trajectory)
    payload = {
        "time": time_values,
        "q": q,
        "dq": dq,
        "ddq": ddq,
        "jointNames": np.asarray(trajectory.joint_names, dtype=object),
        "computationTime": float(result.computation_time),
        "executionTime": float(result.execution_time),
        "sampleTime": float(result.sample_time),
        "targetCount": int(getattr(result, "target_count", 1)),
        "failedTargetIndex": int(getattr(result, "failed_target_index", 0xFFFFFFFF)),
        "segmentComputationTimes": np.asarray(
            getattr(result, "segment_computation_times", []), dtype=float
        ),
        "segmentExecutionTimes": np.asarray(
            getattr(result, "segment_execution_times", []), dtype=float
        ),
    }

    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".mat":
        try:
            from scipy.io import savemat
        except ImportError:
            raise ImportError(
                "Saving .mat requires scipy. Use a .npz output or install scipy."
            )
        savemat(file_path, payload, do_compression=True)
    else:
        if extension != ".npz":
            file_path = file_path + ".npz"
        np.savez_compressed(file_path, **payload)

    return file_path, time_values, q, dq, ddq


def main():
    rospy.init_node("send_world_target_goal")

    action_name = str(
        rospy.get_param("~action_name", "/rrt_connect/plan_world_target")
    )
    world_frame = str(rospy.get_param("~world_frame", "world"))
    mounting_mode = str(rospy.get_param("~mounting_mode", "pedestal"))

    base_xyz = rospy.get_param("~base_xyz_world", [0.0, 0.0, 0.0])
    base_rpy_deg = rospy.get_param("~base_rpy_deg", [0.0, 0.0, 0.0])
    target_xyz_value = rospy.get_param(
        "~target_xyz_world", [0.5, 0.0, 0.35]
    )
    target_rpy_value = rospy.get_param("~target_rpy_deg", [0.0, 90.0, 0.0])
    target_xyz, target_rpy_rad = _target_matrices(
        target_xyz_value,
        target_rpy_value,
    )

    joint_names = rospy.get_param("~joint_names", [])
    start_positions = rospy.get_param("~start_positions", [])
    allowed_computation_time = float(
        rospy.get_param("~allowed_computation_time", 29.0)
    )
    desired_trajectory_time = float(
        rospy.get_param("~desired_trajectory_time", 8.0)
    )
    random_seed = int(rospy.get_param("~random_seed", 1))
    return_diagnostics = bool(rospy.get_param("~return_diagnostics", True))
    output_file = str(
        rospy.get_param(
            "~output_file",
            os.path.expanduser("~/rrt_connect_outputs/world_target.mat"),
        )
    )

    client = actionlib.SimpleActionClient(
        action_name, PlanWorldTargetAction
    )
    rospy.loginfo("Waiting for action server: %s", action_name)
    if not client.wait_for_server(rospy.Duration(60.0)):
        rospy.logerr("Action server was not found.")
        return

    goal = PlanWorldTargetGoal()
    _set_pose(
        goal.base_pose,
        world_frame,
        base_xyz,
        np.deg2rad(np.asarray(base_rpy_deg, dtype=float)),
    )

    # Always fill the legacy single-target field with the first target.
    _set_pose(
        goal.target_pose,
        world_frame,
        target_xyz[0, :],
        target_rpy_rad[0, :],
    )

    if target_xyz.shape[0] > 1:
        for index in range(target_xyz.shape[0]):
            goal.target_poses.append(
                _make_pose(world_frame, target_xyz[index, :], target_rpy_rad[index, :])
            )

    goal.mounting_mode = mounting_mode
    goal.allowed_computation_time = allowed_computation_time
    goal.desired_trajectory_time = desired_trajectory_time
    goal.random_seed = random_seed
    goal.return_diagnostics = return_diagnostics

    # Production default: leave empty so the node reads the latest /joint_states.
    # Offline tests may explicitly set these two arrays in the YAML.
    if len(start_positions) > 0:
        goal.start_state.name = [str(name) for name in joint_names]
        goal.start_state.position = [float(value) for value in start_positions]

    rospy.loginfo("Sending %d TCP target(s).", int(target_xyz.shape[0]))
    client.send_goal(goal, feedback_cb=_feedback)
    client.wait_for_result()
    result = client.get_result()

    if result is None:
        rospy.logerr("No action result was received.")
        return

    if not result.success:
        rospy.logerr(
            "Planning failed: code=%d message=%s target_count=%d failed_index=%d workspace=%s ik=%s trajectory=%s",
            result.error_code,
            result.message,
            int(getattr(result, "target_count", 1)),
            int(getattr(result, "failed_target_index", 0xFFFFFFFF)),
            result.workspace_reason,
            result.ik_reason,
            result.trajectory_reason,
        )
        return

    saved_file, time_values, q, dq, ddq = _save_output(
        output_file, result.trajectory, result
    )
    rospy.loginfo(
        "TCP contract: frame=%s flange=%s source=%s start_source=%s",
        result.tcp_frame_name,
        result.flange_frame_name,
        result.tcp_source,
        getattr(result, "start_state_source", ""),
    )
    rospy.loginfo(
        "Planning succeeded: targets=%d points=%d joints=%d computation=%.3f s execution=%.3f s",
        int(getattr(result, "target_count", 1)),
        q.shape[0],
        q.shape[1],
        result.computation_time,
        result.execution_time,
    )
    rospy.loginfo(
        "Trajectory fields: time=%s q=%s dq=%s ddq=%s",
        str(time_values.shape),
        str(q.shape),
        str(dq.shape),
        str(ddq.shape),
    )
    rospy.loginfo("Saved trajectory: %s", saved_file)


if __name__ == "__main__":
    main()
