#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Single ROS1 node for the complete world-TCP RRT trajectory pipeline.

One action request supplies:
    world_M_base
    current joint state (or the node uses /joint_states)
    world_M_gripper_tcp_goal

The same node performs:
    environment construction -> workspace check -> IK -> RRT-Connect ->
    Shortcut -> certified B-spline/safe fallback -> TOPP-RA/time law ->
    uniform control resampling.

The returned trajectory_msgs/JointTrajectory contains time, position, velocity
and acceleration in every JointTrajectoryPoint.
"""
from __future__ import absolute_import, division, print_function

import math
import threading
import time


import actionlib
import numpy as np
import rospy

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rrt_connect_msgs.msg import (
    PlanWorldTargetAction,
    PlanWorldTargetFeedback,
    PlanWorldTargetResult,
)
from rrt_connect_planner.e03_config import e03_config
from rrt_connect_planner.kinematics_utils import rotation_to_rpy
from rrt_connect_planner.obstacle_environment import obstacle_create
from rrt_connect_planner.prepare_rrt_parallel_pool import (
    prepare_rrt_parallel_pool,
)
from rrt_connect_planner.ros_conversions import (
    matrix_to_pose_components,
    pose_components_to_matrix,
    reorder_joint_positions,
    validate_trajectory_arrays,
)
from rrt_connect_planner.world_target_planner import plan_world_target_rrt
from rrt_connect_planner.path_validation import rrt_validate_path


ERROR_SUCCESS = 0
ERROR_INVALID_REQUEST = -1
ERROR_START_STATE_UNAVAILABLE = -2
ERROR_CONTEXT_BUILD_FAILED = -3
ERROR_PLANNING_FAILED = -4
ERROR_PREEMPTED = -5
ERROR_INTERNAL = -6
NO_CANDIDATE_INDEX = 0xFFFFFFFF


def _get_field(data, name, default_value=None):
    if data is None:
        return default_value
    if isinstance(data, dict):
        return data.get(name, default_value)
    return getattr(data, name, default_value)


def _finite_positive(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(value) and value > 0.0


class _SimpleData(object):
    """Tiny mutable record compatible with Python 2.7 and _get_field."""

    pass


class RRTConnectWorldTrajectoryNode(object):
    """Persistent single-node wrapper around plan_world_target_rrt."""

    def __init__(self):
        self.config_yaml = str(rospy.get_param("~config_yaml", ""))
        self.urdf_path = str(rospy.get_param("~urdf_path", ""))
        self.default_mounting_mode = str(
            rospy.get_param("~default_mounting_mode", "pedestal")
        )
        self.joint_states_topic = str(
            rospy.get_param("~joint_states_topic", "/joint_states")
        )
        self.joint_state_wait_timeout = float(
            rospy.get_param("~joint_state_wait_timeout", 2.0)
        )
        self.joint_state_max_age = float(
            rospy.get_param("~joint_state_max_age", 1.0)
        )
        self.context_pose_tolerance = float(
            rospy.get_param("~context_pose_tolerance", 1.0e-10)
        )
        self.validate_multi_target_path = bool(
            rospy.get_param("~validate_multi_target_path", True)
        )

        if not self.config_yaml:
            self.config_yaml = None
        if not self.urdf_path:
            self.urdf_path = None

        self._joint_state_lock = threading.Lock()
        self._latest_joint_state = None
        self._context_key = None
        self._cfg = None
        self._obstacle = None

        self._joint_state_subscriber = rospy.Subscriber(
            self.joint_states_topic,
            JointState,
            self._joint_state_callback,
            queue_size=1,
        )

        self._warm_optional_parallel_pool()

        self.server = actionlib.SimpleActionServer(
            "~plan_world_target",
            PlanWorldTargetAction,
            execute_cb=self._execute_world_target,
            auto_start=False,
        )
        self.server.start()

        rospy.loginfo(
            "Single-node world TCP planner ready: %s/plan_world_target",
            rospy.get_name(),
        )
        rospy.loginfo(
            "Goal contract: base_pose=world_M_%s, target_pose=world_M_gripper_TCP",
            "base",
        )
        rospy.loginfo(
            "Production start-state source: latest %s unless the action goal explicitly fills start_state",
            self.joint_states_topic,
        )
        rospy.loginfo(
            "Target contract: empty target_poses => one target_pose; non-empty target_poses => ordered continuous target sequence"
        )

    def _joint_state_callback(self, message):
        with self._joint_state_lock:
            self._latest_joint_state = message

    def _warm_optional_parallel_pool(self):
        if not bool(rospy.get_param("~warm_parallel_pool", True)):
            return
        try:
            cfg = e03_config(
                yaml_path=self.config_yaml,
                urdf_path=self.urdf_path,
                load_robot_model=False,
                validate=False,
            )
            if bool(cfg.rrt.useParallelPortfolio):
                report = prepare_rrt_parallel_pool(
                    int(cfg.rrt.portfolioWorkerCount)
                )
                rospy.loginfo(
                    "RRT portfolio pool: available=%s created=%s workers=%s reason=%s",
                    str(report.available),
                    str(report.created),
                    str(report.workerCount),
                    str(report.reason),
                )
        except Exception as exc:
            rospy.logwarn(
                "Parallel-pool warm-up skipped: %s", str(exc)
            )

    def _publish_feedback(self, stage, progress, detail=""):
        feedback = PlanWorldTargetFeedback()
        feedback.stage = str(stage)
        feedback.progress = float(max(0.0, min(1.0, progress)))
        feedback.iteration = 0
        feedback.start_tree_nodes = 0
        feedback.goal_tree_nodes = 0
        feedback.detail = str(detail)
        self.server.publish_feedback(feedback)

    @staticmethod
    def _message_pose_to_matrix(pose_stamped):
        position = pose_stamped.pose.position
        orientation = pose_stamped.pose.orientation
        return pose_components_to_matrix(
            [position.x, position.y, position.z],
            [orientation.x, orientation.y, orientation.z, orientation.w],
        )

    @staticmethod
    def _matrix_to_pose_stamped(transform, frame_name, stamp=None):
        xyz, quaternion = matrix_to_pose_components(transform)
        message = PoseStamped()
        message.header.frame_id = str(frame_name)
        message.header.stamp = rospy.Time.now() if stamp is None else stamp
        message.pose.position.x = float(xyz[0])
        message.pose.position.y = float(xyz[1])
        message.pose.position.z = float(xyz[2])
        message.pose.orientation.x = float(quaternion[0])
        message.pose.orientation.y = float(quaternion[1])
        message.pose.orientation.z = float(quaternion[2])
        message.pose.orientation.w = float(quaternion[3])
        return message

    @staticmethod
    def _normalise_pose_message(pose_stamped, frame_name):
        transform = RRTConnectWorldTrajectoryNode._message_pose_to_matrix(
            pose_stamped
        )
        return RRTConnectWorldTrajectoryNode._matrix_to_pose_stamped(
            transform, frame_name
        )

    @staticmethod
    def _context_key_from_pose(mounting_mode, base_transform, tolerance):
        tolerance = max(float(tolerance), 1.0e-14)
        quantized = np.round(
            np.asarray(base_transform, dtype=float).reshape(-1) / tolerance
        ).astype(np.int64)
        return (str(mounting_mode), tuple(quantized.tolist()))

    def _build_or_reuse_context(self, mounting_mode, base_transform):
        base_xyz = np.asarray(base_transform[0:3, 3], dtype=float)
        base_rpy = rotation_to_rpy(base_transform[0:3, 0:3])
        key = self._context_key_from_pose(
            mounting_mode,
            base_transform,
            self.context_pose_tolerance,
        )

        if key == self._context_key and self._cfg is not None:
            return self._cfg, self._obstacle, True

        cfg = e03_config(
            mounting_mode=mounting_mode,
            base_xyz_world=base_xyz,
            base_rpy_world=base_rpy,
            yaml_path=self.config_yaml,
            urdf_path=self.urdf_path,
            load_robot_model=True,
            validate=True,
        )
        obstacle = obstacle_create(cfg)

        self._context_key = key
        self._cfg = cfg
        self._obstacle = obstacle
        return cfg, obstacle, False

    def _wait_for_latest_joint_state(self):
        deadline = time.time() + max(0.0, self.joint_state_wait_timeout)
        while not rospy.is_shutdown():
            with self._joint_state_lock:
                message = self._latest_joint_state
            if message is not None:
                return message
            if time.time() >= deadline:
                return None
            rospy.sleep(0.02)
        return None

    def _resolve_start_state(self, goal_start_state, joint_names):
        if len(goal_start_state.position) > 0:
            return reorder_joint_positions(
                goal_start_state.name,
                goal_start_state.position,
                joint_names,
            ), "action_goal"

        latest = self._wait_for_latest_joint_state()
        if latest is None:
            raise RuntimeError(
                "start_state is empty and no JointState was received from {} "
                "within {:.3f} s.".format(
                    self.joint_states_topic,
                    self.joint_state_wait_timeout,
                )
            )
        if (
            self.joint_state_max_age > 0.0
            and latest.header.stamp != rospy.Time()
        ):
            age = (rospy.Time.now() - latest.header.stamp).to_sec()
            if age > self.joint_state_max_age:
                raise RuntimeError(
                    "latest JointState is stale: age={:.3f} s, limit={:.3f} s.".format(
                        age, self.joint_state_max_age
                    )
                )
        return reorder_joint_positions(
            latest.name,
            latest.position,
            joint_names,
        ), "latest_joint_states"

    @staticmethod
    def _trajectory_message(plan_result, cfg):
        time_values, q, dq, ddq = validate_trajectory_arrays(
            plan_result.time,
            plan_result.q,
            plan_result.dq,
            plan_result.ddq,
            nq=cfg.nq,
        )
        trajectory = JointTrajectory()
        trajectory.header.stamp = rospy.Time.now()
        trajectory.joint_names = [str(name) for name in cfg.jointNames]

        for index in range(time_values.size):
            point = JointTrajectoryPoint()
            point.positions = [float(value) for value in q[index, :]]
            point.velocities = [float(value) for value in dq[index, :]]
            point.accelerations = [float(value) for value in ddq[index, :]]
            point.time_from_start = rospy.Duration.from_sec(
                float(time_values[index])
            )
            trajectory.points.append(point)

        return trajectory, time_values

    @staticmethod
    def _trajectory_message_from_arrays(time_values, q, dq, ddq, cfg):
        time_values, q, dq, ddq = validate_trajectory_arrays(
            time_values,
            q,
            dq,
            ddq,
            nq=cfg.nq,
        )
        trajectory = JointTrajectory()
        trajectory.header.stamp = rospy.Time.now()
        trajectory.joint_names = [str(name) for name in cfg.jointNames]
        for index in range(time_values.size):
            point = JointTrajectoryPoint()
            point.positions = [float(value) for value in q[index, :]]
            point.velocities = [float(value) for value in dq[index, :]]
            point.accelerations = [float(value) for value in ddq[index, :]]
            point.time_from_start = rospy.Duration.from_sec(
                float(time_values[index])
            )
            trajectory.points.append(point)
        return trajectory, time_values

    def _target_pose_messages(self, goal):
        target_sequence = []
        if hasattr(goal, "target_poses") and len(goal.target_poses) > 0:
            target_sequence = list(goal.target_poses)
        else:
            target_sequence = [goal.target_pose]
        if len(target_sequence) < 1:
            raise ValueError("At least one TCP target pose is required.")
        return target_sequence

    def _normalised_target_pose_messages(self, target_messages, frame_name):
        return [
            self._normalise_pose_message(message, frame_name)
            for message in target_messages
        ]

    def _target_transforms(self, target_messages):
        return [self._message_pose_to_matrix(message) for message in target_messages]

    def _configure_result_model_fields(self, result, cfg, accepted_targets):
        result.tcp_frame_name = str(cfg.eeName)
        result.flange_frame_name = str(cfg.flangeName)
        result.tcp_source = str(cfg.robot.tcp_source)
        result.target_count = int(len(accepted_targets))
        result.failed_target_index = NO_CANDIDATE_INDEX
        result.accepted_target_poses = list(accepted_targets)
        if accepted_targets:
            result.accepted_target_pose = accepted_targets[-1]

    def _append_segment_diagnostics(self, result, segment_result):
        workspace_reason, ik_reason, trajectory_reason = (
            self._result_reason_fields(segment_result)
        )
        result.segment_reasons.append(str(_get_field(segment_result, "reason", "")))
        result.segment_workspace_reasons.append(workspace_reason)
        result.segment_ik_reasons.append(ik_reason)
        result.segment_trajectory_reasons.append(trajectory_reason)
        result.segment_computation_times.append(
            float(_get_field(segment_result, "computationTime", 0.0))
        )
        segment_time = np.asarray(
            _get_field(segment_result, "time", np.zeros(0)), dtype=float
        ).reshape(-1)
        if segment_time.size > 0:
            result.segment_execution_times.append(float(segment_time[-1]))
        else:
            result.segment_execution_times.append(0.0)

    def _make_combined_plan_record(self, time_values, q, dq, ddq,
                                   segment_results, wall_elapsed):
        record = _SimpleData()
        record.success = True
        record.reason = "success"
        record.time = np.asarray(time_values, dtype=float)
        record.q = np.asarray(q, dtype=float)
        record.dq = np.asarray(dq, dtype=float)
        record.ddq = np.asarray(ddq, dtype=float)
        record.qGoal = record.q[-1, :].copy()
        record.computationTime = float(wall_elapsed)
        record.segmentResults = list(segment_results)
        record.goalFK = _get_field(segment_results[-1], "goalFK", None)
        record.ik = _get_field(segment_results[-1], "ik", None)
        record.workspace = _get_field(segment_results[-1], "workspace", None)
        record.trajectoryReport = _get_field(
            segment_results[-1], "trajectoryReport", None
        )
        record.goalCandidates = np.zeros((0, record.q.shape[1]), dtype=float)
        record.selectedGoalCandidatePythonIndex = float("nan")

        stage = _SimpleData()
        stage.ik = 0.0
        stage.trajectoryPlanning = 0.0
        for item in segment_results:
            item_stage = _get_field(item, "stageTime", None)
            stage.ik += float(_get_field(item_stage, "ik", 0.0))
            stage.trajectoryPlanning += float(
                _get_field(item_stage, "trajectoryPlanning", 0.0)
            )
        record.stageTime = stage

        trajectory = _SimpleData()
        trajectory.sampleTime = (
            float(np.median(np.diff(record.time)))
            if record.time.size > 1 else 0.0
        )
        record.trajectory = trajectory
        return record

    def _plan_continuous_targets(self, cfg, obstacle, q_start,
                                 target_transforms, options, action_result):
        segment_results = []
        achieved_poses = []
        combined_time = []
        combined_q = []
        combined_dq = []
        combined_ddq = []
        q_current = np.asarray(q_start, dtype=float).reshape(-1)
        wall_start = time.time()

        for target_index, target_transform in enumerate(target_transforms):
            progress = 0.15 + 0.75 * float(target_index) / max(1, len(target_transforms))
            self._publish_feedback(
                "planning_segment_{}".format(target_index + 1),
                progress,
                "planning target {}/{}".format(
                    target_index + 1, len(target_transforms)
                ),
            )
            segment_result = plan_world_target_rrt(
                cfg,
                obstacle,
                q_current,
                target_transform,
                dict(options),
            )
            segment_results.append(segment_result)
            self._append_segment_diagnostics(action_result, segment_result)

            if not bool(_get_field(segment_result, "success", False)):
                action_result.failed_target_index = int(target_index)
                failure = _SimpleData()
                failure.success = False
                failure.reason = "segment_{}_failed:{}".format(
                    target_index + 1,
                    str(_get_field(segment_result, "reason", "planning_failed")),
                )
                failure.computationTime = float(time.time() - wall_start)
                failure.stageTime = _get_field(segment_result, "stageTime", None)
                failure.ik = _get_field(segment_result, "ik", None)
                failure.workspace = _get_field(segment_result, "workspace", None)
                failure.trajectoryReport = _get_field(
                    segment_result, "trajectoryReport", None
                )
                return failure

            time_values, q, dq, ddq = validate_trajectory_arrays(
                segment_result.time,
                segment_result.q,
                segment_result.dq,
                segment_result.ddq,
                nq=cfg.nq,
            )
            if target_index == 0:
                start_row = 0
                time_offset = 0.0
            else:
                continuity_error = float(
                    np.max(np.abs(np.asarray(combined_q[-1]) - q[0, :]))
                )
                if continuity_error > 1.0e-10:
                    action_result.failed_target_index = int(target_index)
                    failure = _SimpleData()
                    failure.success = False
                    failure.reason = (
                        "segment_{}_start_not_continuous:error={:.3e}".format(
                            target_index + 1, continuity_error
                        )
                    )
                    failure.computationTime = float(time.time() - wall_start)
                    failure.stageTime = _get_field(segment_result, "stageTime", None)
                    failure.ik = _get_field(segment_result, "ik", None)
                    failure.workspace = _get_field(segment_result, "workspace", None)
                    failure.trajectoryReport = _get_field(
                        segment_result, "trajectoryReport", None
                    )
                    return failure
                start_row = 1
                time_offset = float(combined_time[-1])

            for row in range(start_row, time_values.size):
                combined_time.append(float(time_offset + time_values[row]))
                combined_q.append(q[row, :].copy())
                combined_dq.append(dq[row, :].copy())
                combined_ddq.append(ddq[row, :].copy())

            q_current = q[-1, :].copy()
            goal_fk = _get_field(segment_result, "goalFK", None)
            if goal_fk is not None:
                achieved_poses.append(
                    self._matrix_to_pose_stamped(goal_fk.TWorldTCP, cfg.worldName)
                )

        combined_q_array = np.asarray(combined_q, dtype=float)
        if self.validate_multi_target_path and len(target_transforms) > 1:
            valid, validation_report = rrt_validate_path(
                combined_q_array,
                obstacle,
            )
            if not valid:
                failure = _SimpleData()
                failure.success = False
                failure.reason = "combined_validation_failed:{}".format(
                    str(_get_field(validation_report, "reason", "unknown"))
                )
                failure.computationTime = float(time.time() - wall_start)
                failure.stageTime = _SimpleData()
                failure.stageTime.ik = 0.0
                failure.stageTime.trajectoryPlanning = 0.0
                failure.ik = _get_field(segment_results[-1], "ik", None)
                failure.workspace = _get_field(segment_results[-1], "workspace", None)
                failure.trajectoryReport = validation_report
                return failure

        record = self._make_combined_plan_record(
            np.asarray(combined_time, dtype=float),
            combined_q_array,
            np.asarray(combined_dq, dtype=float),
            np.asarray(combined_ddq, dtype=float),
            segment_results,
            time.time() - wall_start,
        )
        record.achievedPoses = achieved_poses
        return record

    @staticmethod
    def _result_reason_fields(plan_result):
        workspace_reason = str(
            _get_field(_get_field(plan_result, "workspace", None), "reason", "")
        )
        ik_reason = str(
            _get_field(_get_field(plan_result, "ik", None), "reason", "")
        )
        trajectory_reason = str(
            _get_field(
                _get_field(plan_result, "trajectoryReport", None),
                "message",
                _get_field(plan_result, "reason", ""),
            )
        )
        return workspace_reason, ik_reason, trajectory_reason

    def _preempt_if_requested(self, result, message):
        if not (self.server.is_preempt_requested() or rospy.is_shutdown()):
            return False
        result.success = False
        result.error_code = ERROR_PREEMPTED
        result.message = str(message)
        self.server.set_preempted(result, result.message)
        return True

    def _validate_frame(self, supplied_frame, configured_world, field_name):
        supplied_frame = str(supplied_frame).strip()
        if supplied_frame and supplied_frame != str(configured_world):
            raise ValueError(
                "{}.header.frame_id='{}', expected '{}'.".format(
                    field_name, supplied_frame, configured_world
                )
            )

    def _execute_world_target(self, goal):
        action_result = PlanWorldTargetResult()
        action_result.selected_goal_candidate_index = NO_CANDIDATE_INDEX
        action_result.failed_target_index = NO_CANDIDATE_INDEX

        try:
            if self._preempt_if_requested(
                action_result, "preempted_before_context_build"
            ):
                return

            self._publish_feedback(
                "validating_request", 0.02,
                "checking world/base/TCP target contract",
            )

            base_transform = self._message_pose_to_matrix(goal.base_pose)
            target_messages = self._target_pose_messages(goal)
            mounting_mode = str(goal.mounting_mode).strip()
            if not mounting_mode:
                mounting_mode = self.default_mounting_mode

            self._publish_feedback(
                "building_context", 0.08,
                "loading/reusing robot and obstacle model",
            )
            try:
                cfg, obstacle, reused = self._build_or_reuse_context(
                    mounting_mode,
                    base_transform,
                )
            except Exception as exc:
                action_result.success = False
                action_result.error_code = ERROR_CONTEXT_BUILD_FAILED
                action_result.message = "context_build_failed:{}".format(str(exc))
                self.server.set_aborted(action_result, action_result.message)
                return

            self._validate_frame(
                goal.base_pose.header.frame_id, cfg.worldName, "base_pose"
            )
            for pose_index, pose_message in enumerate(target_messages):
                self._validate_frame(
                    pose_message.header.frame_id,
                    cfg.worldName,
                    "target_poses[{}]".format(pose_index),
                )

            accepted_targets = self._normalised_target_pose_messages(
                target_messages, cfg.worldName
            )
            target_transforms = self._target_transforms(target_messages)

            action_result.accepted_base_pose = self._normalise_pose_message(
                goal.base_pose, cfg.worldName
            )
            self._configure_result_model_fields(
                action_result, cfg, accepted_targets
            )

            if self._preempt_if_requested(
                action_result, "preempted_after_context_build"
            ):
                return

            try:
                q_start, start_source = self._resolve_start_state(
                    goal.start_state, cfg.jointNames
                )
            except Exception as exc:
                action_result.success = False
                action_result.error_code = ERROR_START_STATE_UNAVAILABLE
                action_result.message = "start_state_unavailable:{}".format(
                    str(exc)
                )
                self.server.set_aborted(action_result, action_result.message)
                return
            action_result.start_state_source = str(start_source)

            options = {
                "randomSeed": int(goal.random_seed),
                "printSummary": bool(goal.return_diagnostics),
            }
            if _finite_positive(goal.allowed_computation_time):
                options["maxComputationTime"] = float(
                    goal.allowed_computation_time
                )
            if _finite_positive(goal.desired_trajectory_time):
                options["desiredTrajectoryTime"] = float(
                    goal.desired_trajectory_time
                )

            self._publish_feedback(
                "planning",
                0.15,
                "targets={} context_reused={} start_source={} tcp_source={}".format(
                    len(target_transforms), reused, start_source,
                    cfg.robot.tcp_source,
                ),
            )

            if len(target_transforms) == 1:
                plan_result = plan_world_target_rrt(
                    cfg,
                    obstacle,
                    q_start,
                    target_transforms[0],
                    options,
                )
                self._append_segment_diagnostics(action_result, plan_result)
                goal_fk = _get_field(plan_result, "goalFK", None)
                if goal_fk is not None:
                    action_result.achieved_tcp_poses.append(
                        self._matrix_to_pose_stamped(
                            goal_fk.TWorldTCP, cfg.worldName
                        )
                    )
            else:
                plan_result = self._plan_continuous_targets(
                    cfg,
                    obstacle,
                    q_start,
                    target_transforms,
                    options,
                    action_result,
                )

            workspace_reason, ik_reason, trajectory_reason = (
                self._result_reason_fields(plan_result)
            )
            action_result.workspace_reason = workspace_reason
            action_result.ik_reason = ik_reason
            action_result.trajectory_reason = trajectory_reason
            action_result.computation_time = float(
                _get_field(plan_result, "computationTime", 0.0)
            )
            stage_time = _get_field(plan_result, "stageTime", None)
            action_result.ik_time = float(_get_field(stage_time, "ik", 0.0))
            action_result.trajectory_planning_time = float(
                _get_field(stage_time, "trajectoryPlanning", 0.0)
            )

            goal_candidates = np.asarray(
                _get_field(plan_result, "goalCandidates", np.zeros((0, 0))),
                dtype=float,
            )
            action_result.goal_candidate_count = int(
                0 if goal_candidates.size == 0 else goal_candidates.shape[0]
            )

            selected_index = _get_field(
                plan_result, "selectedGoalCandidatePythonIndex", float("nan")
            )
            if np.isfinite(float(selected_index)):
                action_result.selected_goal_candidate_index = int(selected_index)

            ik_report = _get_field(plan_result, "ik", None)
            action_result.position_error = float(
                _get_field(ik_report, "positionError", float("nan"))
            )
            action_result.orientation_error = float(
                _get_field(ik_report, "orientationError", float("nan"))
            )

            if self._preempt_if_requested(
                action_result, "preempted_after_planning"
            ):
                return

            if not bool(_get_field(plan_result, "success", False)):
                action_result.success = False
                action_result.error_code = ERROR_PLANNING_FAILED
                action_result.message = str(
                    _get_field(plan_result, "reason", "planning_failed")
                )
                self.server.set_aborted(action_result, action_result.message)
                return

            trajectory, time_values = self._trajectory_message(plan_result, cfg)
            action_result.trajectory = trajectory
            action_result.execution_time = float(time_values[-1])
            action_result.sample_time = float(
                _get_field(
                    _get_field(plan_result, "trajectory", None),
                    "sampleTime",
                    np.median(np.diff(time_values)),
                )
            )

            q_goal = np.asarray(plan_result.qGoal, dtype=float).reshape(-1)
            action_result.selected_goal_state = JointState()
            action_result.selected_goal_state.header.stamp = rospy.Time.now()
            action_result.selected_goal_state.name = [
                str(name) for name in cfg.jointNames
            ]
            action_result.selected_goal_state.position = [
                float(value) for value in q_goal
            ]

            goal_fk = _get_field(plan_result, "goalFK", None)
            if goal_fk is not None:
                action_result.achieved_tcp_pose = self._matrix_to_pose_stamped(
                    goal_fk.TWorldTCP, cfg.worldName
                )
            elif action_result.achieved_tcp_poses:
                action_result.achieved_tcp_pose = action_result.achieved_tcp_poses[-1]

            achieved_poses = _get_field(plan_result, "achievedPoses", None)
            if achieved_poses is not None:
                action_result.achieved_tcp_poses = list(achieved_poses)

            action_result.success = True
            action_result.error_code = ERROR_SUCCESS
            action_result.message = "success"
            self._publish_feedback(
                "complete",
                1.0,
                "{} targets, {} trajectory samples, {:.3f} s execution".format(
                    len(target_transforms), len(trajectory.points),
                    action_result.execution_time,
                ),
            )
            self.server.set_succeeded(action_result, action_result.message)

        except ValueError as exc:
            action_result.success = False
            action_result.error_code = ERROR_INVALID_REQUEST
            action_result.message = "invalid_request:{}".format(str(exc))
            self.server.set_aborted(action_result, action_result.message)
        except Exception as exc:
            rospy.logerr("Unhandled planning-node exception: %s", str(exc))
            action_result.success = False
            action_result.error_code = ERROR_INTERNAL
            action_result.message = "node_exception:{}".format(str(exc))
            self.server.set_aborted(action_result, action_result.message)


def main():
    rospy.init_node("rrt_connect")
    RRTConnectWorldTrajectoryNode()
    rospy.spin()


if __name__ == "__main__":
    main()
