#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
沿已经验证的关节路径执行“加权弧长 PCHIP + 全局五次时间律”。

对应 MATLAB：
    trajectory_time_parameterization.m

本函数不重新规划几何路径。与严格折线安全版本不同，PCHIP 可能在拐点处
偏离原折线，所以当 options.checkCollision=True 时必须重新验证输出轨迹。
"""

from __future__ import absolute_import, division, print_function

import math

import numpy as np

from .config_node import ConfigNode
from .path_validation import rrt_validate_path


def _get(data, name, default=None):
    if isinstance(data, dict):
        return data.get(name, default)
    return getattr(data, name, default)


def _set_default(options, name, value):
    if not hasattr(options, name) or getattr(options, name) is None:
        setattr(options, name, value)


def _as_node(options):
    if options is None:
        return ConfigNode()
    if isinstance(options, ConfigNode):
        return options.copy()
    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)
    raise TypeError("options must be dict, ConfigNode or None.")


def _expand_per_joint(value, nq, name, nonnegative=False):
    value = np.asarray(value, dtype=float).reshape(-1)
    if value.size == 1:
        value = np.repeat(value, int(nq))
    invalid_sign = np.any(value < 0.0) if nonnegative else np.any(value <= 0.0)
    if value.size != int(nq) or not np.all(np.isfinite(value)) or invalid_sign:
        qualifier = "non-negative" if nonnegative else "positive"
        raise ValueError(
            "{} must be a finite {} scalar or vector of length {}.".format(
                name, qualifier, nq
            )
        )
    return value


def _joint_names(cfg, nq):
    names = _get(cfg, "jointNames", None)
    if names is None or len(names) != int(nq):
        return ["joint_{}".format(index + 1) for index in range(int(nq))]
    return [str(name) for name in names]


def _apply_defaults(options, cfg, obstacle, nq):
    options = _as_node(options)
    if not hasattr(options, "desiredTime"):
        raise ValueError("options.desiredTime is required.")

    _set_default(options, "sampleTime", _get(cfg, "controlPeriod", 0.01))

    velocity_default = _get(cfg, "qdPlanMax", _get(cfg, "qdMax", None))
    if velocity_default is None and not hasattr(options, "velocityLimits"):
        raise ValueError("Velocity limits are missing from cfg and options.")
    _set_default(options, "velocityLimits", velocity_default)

    acceleration_default = _get(cfg, "qddSoftMax", None)
    if acceleration_default is None and not hasattr(options, "accelerationLimits"):
        raise ValueError("Acceleration limits are missing from cfg and options.")
    _set_default(options, "accelerationLimits", acceleration_default)

    path_weight_default = _get(obstacle, "Weight", _get(obstacle, "weight", None))
    if path_weight_default is None:
        path_weight_default = np.ones(int(nq), dtype=float)
    _set_default(options, "pathWeights", path_weight_default)
    _set_default(options, "autoScaleIfInfeasible", False)
    _set_default(options, "timeScaleSafetyFactor", 1.01)
    _set_default(options, "maxAutoScaleIterations", 12)
    _set_default(options, "feasibilityTolerance", 1.0e-6)
    _set_default(options, "duplicateTolerance", 1.0e-12)
    _set_default(options, "checkCollision", True)
    _set_default(options, "collisionTimeBudget", float("inf"))

    options.velocityLimits = _expand_per_joint(
        options.velocityLimits, nq, "velocityLimits"
    )
    options.accelerationLimits = _expand_per_joint(
        options.accelerationLimits, nq, "accelerationLimits"
    )
    options.pathWeights = _expand_per_joint(
        options.pathWeights, nq, "pathWeights", nonnegative=True
    )
    if not np.any(options.pathWeights > 0.0):
        raise ValueError("At least one path weight must be positive.")

    if not np.isfinite(float(options.desiredTime)) or float(options.desiredTime) <= 0:
        raise ValueError("desiredTime must be finite and positive.")
    if not np.isfinite(float(options.sampleTime)) or float(options.sampleTime) <= 0:
        raise ValueError("sampleTime must be finite and positive.")
    if (
        not np.isfinite(float(options.timeScaleSafetyFactor))
        or float(options.timeScaleSafetyFactor) < 1.0
    ):
        raise ValueError("timeScaleSafetyFactor must be finite and >=1.")
    if int(options.maxAutoScaleIterations) < 1:
        raise ValueError("maxAutoScaleIterations must be a positive integer.")
    for name in ("feasibilityTolerance", "duplicateTolerance"):
        value = float(getattr(options, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("{} must be finite and non-negative.".format(name))
    for name in ("autoScaleIfInfeasible", "checkCollision"):
        if not isinstance(getattr(options, name), (bool, np.bool_)):
            raise ValueError("{} must be bool.".format(name))
    return options


def _prepare_geometric_path(path, weights, duplicate_tolerance):
    weighted_segment_length = np.sqrt(
        np.sum(np.square(np.diff(path, axis=0)) * weights.reshape(1, -1), axis=1)
    )
    keep = np.concatenate(
        (np.asarray([True]), weighted_segment_length > float(duplicate_tolerance))
    )
    path = path[keep, :]
    if path.shape[0] < 2:
        raise ValueError("Path has zero weighted length after duplicate removal.")
    weighted_segment_length = np.sqrt(
        np.sum(np.square(np.diff(path, axis=0)) * weights.reshape(1, -1), axis=1)
    )
    cumulative = np.concatenate((np.asarray([0.0]), np.cumsum(weighted_segment_length)))
    total = float(cumulative[-1])
    if total <= float(duplicate_tolerance):
        raise ValueError("Weighted path length is zero.")
    return path, cumulative / total


def _build_timed_trajectory(path, s_nodes, total_time, sample_time, cfg):
    try:
        from scipy.interpolate import PchipInterpolator
    except ImportError as exc:
        raise ImportError("scipy is required for PCHIP time parameterization: {}".format(exc))

    intervals = max(1, int(math.ceil(float(total_time) / float(sample_time))))
    time = np.linspace(0.0, float(total_time), intervals + 1)
    tau = time / float(total_time)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    sd = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / float(total_time)
    sdd = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / float(total_time) ** 2

    nq = int(path.shape[1])
    position = np.zeros((time.size, nq), dtype=float)
    path_first = np.zeros_like(position)
    path_second = np.zeros_like(position)

    for joint_index in range(nq):
        interpolator = PchipInterpolator(s_nodes, path[:, joint_index], extrapolate=False)
        position[:, joint_index] = interpolator(s)
        path_first[:, joint_index] = interpolator.derivative(1)(s)
        path_second[:, joint_index] = interpolator.derivative(2)(s)

    velocity = path_first * sd.reshape(-1, 1)
    acceleration = (
        path_second * np.square(sd).reshape(-1, 1)
        + path_first * sdd.reshape(-1, 1)
    )
    position[0, :] = path[0, :]
    position[-1, :] = path[-1, :]
    velocity[[0, -1], :] = 0.0
    acceleration[[0, -1], :] = 0.0

    trajectory = ConfigNode()
    trajectory.time = time
    trajectory.position = position
    trajectory.velocity = velocity
    trajectory.acceleration = acceleration
    trajectory.q = position.copy()
    trajectory.dq = velocity.copy()
    trajectory.ddq = acceleration.copy()
    trajectory.pathParameter = s
    trajectory.pathParameterVelocity = sd
    trajectory.pathParameterAcceleration = sdd
    trajectory.sampleTime = float(total_time) / float(intervals)
    trajectory.jointNames = _joint_names(cfg, nq)
    trajectory.isUniformTime = True
    trajectory.source = "weighted_arc_length_pchip_with_global_quintic_time_law"
    return trajectory


def _evaluate_limits(trajectory, velocity_limits, acceleration_limits, tolerance):
    maximum_velocity_per_joint = np.max(np.abs(trajectory.velocity), axis=0)
    maximum_acceleration_per_joint = np.max(np.abs(trajectory.acceleration), axis=0)
    velocity_ratio_per_joint = maximum_velocity_per_joint / velocity_limits
    acceleration_ratio_per_joint = maximum_acceleration_per_joint / acceleration_limits
    metrics = ConfigNode()
    metrics.maximumVelocityPerJoint = maximum_velocity_per_joint
    metrics.maximumAccelerationPerJoint = maximum_acceleration_per_joint
    metrics.velocityRatioPerJoint = velocity_ratio_per_joint
    metrics.accelerationRatioPerJoint = acceleration_ratio_per_joint
    metrics.maximumVelocityRatio = float(np.max(velocity_ratio_per_joint))
    metrics.maximumAccelerationRatio = float(np.max(acceleration_ratio_per_joint))
    metrics.velocityFeasible = bool(metrics.maximumVelocityRatio <= 1.0 + tolerance)
    metrics.accelerationFeasible = bool(
        metrics.maximumAccelerationRatio <= 1.0 + tolerance
    )
    return metrics


def trajectory_time_parameterization(path, cfg, obstacle, options=None):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.size == 0 or not np.all(np.isfinite(path)):
        raise ValueError("PFinal must be a non-empty finite 2-D matrix.")
    if path.shape[0] < 2:
        raise ValueError("PFinal must contain at least two points.")
    nq = int(path.shape[1])
    if hasattr(cfg, "nq") and nq != int(cfg.nq):
        raise ValueError("PFinal dimension differs from cfg.nq.")

    original_path_point_count = int(path.shape[0])
    options = _apply_defaults(options, cfg, obstacle, nq)
    path, s_nodes = _prepare_geometric_path(
        path, options.pathWeights, options.duplicateTolerance
    )

    desired_trajectory = _build_timed_trajectory(
        path, s_nodes, options.desiredTime, options.sampleTime, cfg
    )
    desired_metrics = _evaluate_limits(
        desired_trajectory,
        options.velocityLimits,
        options.accelerationLimits,
        float(options.feasibilityTolerance),
    )
    initial_scale = max(
        1.0,
        desired_metrics.maximumVelocityRatio,
        math.sqrt(desired_metrics.maximumAccelerationRatio),
    )
    initial_required = float(options.desiredTime) * initial_scale
    required_time = initial_required
    desired_feasible = bool(
        desired_metrics.velocityFeasible and desired_metrics.accelerationFeasible
    )

    actual_time = float(options.desiredTime)
    trajectory = desired_trajectory
    metrics = desired_metrics
    iterations = 0
    while (
        not (metrics.velocityFeasible and metrics.accelerationFeasible)
        and bool(options.autoScaleIfInfeasible)
        and iterations < int(options.maxAutoScaleIterations)
    ):
        dynamic_scale = max(
            1.0,
            metrics.maximumVelocityRatio,
            math.sqrt(metrics.maximumAccelerationRatio),
        )
        required_time = actual_time * dynamic_scale
        actual_time = required_time * float(options.timeScaleSafetyFactor)
        trajectory = _build_timed_trajectory(
            path, s_nodes, actual_time, options.sampleTime, cfg
        )
        metrics = _evaluate_limits(
            trajectory,
            options.velocityLimits,
            options.accelerationLimits,
            float(options.feasibilityTolerance),
        )
        iterations += 1

    trajectory.desiredTime = float(options.desiredTime)
    trajectory.actualTime = actual_time

    collision_free = True
    collision_report = ConfigNode.from_mapping({"reason": "collision_check_disabled"})
    if bool(options.checkCollision):
        collision_free, collision_report = rrt_validate_path(
            trajectory.position,
            obstacle,
            float(options.collisionTimeBudget),
        )

    start_position_error = float(np.max(np.abs(trajectory.position[0, :] - path[0, :])))
    goal_position_error = float(np.max(np.abs(trajectory.position[-1, :] - path[-1, :])))
    start_velocity_error = float(np.max(np.abs(trajectory.velocity[0, :])))
    goal_velocity_error = float(np.max(np.abs(trajectory.velocity[-1, :])))
    start_acceleration_error = float(np.max(np.abs(trajectory.acceleration[0, :])))
    goal_acceleration_error = float(np.max(np.abs(trajectory.acceleration[-1, :])))
    boundary_tolerance = 1.0e-10
    boundary_valid = bool(
        start_position_error <= boundary_tolerance
        and goal_position_error <= boundary_tolerance
        and start_velocity_error <= boundary_tolerance
        and goal_velocity_error <= boundary_tolerance
        and start_acceleration_error <= boundary_tolerance
        and goal_acceleration_error <= boundary_tolerance
    )

    report = ConfigNode()
    report.timeLaw = "quintic"
    report.pathInterpolation = "pchip"
    report.originalPathPointCount = original_path_point_count
    report.uniquePathPointCount = int(path.shape[0])
    report.trajectorySampleCount = int(trajectory.time.size)
    report.desiredTime = float(options.desiredTime)
    report.actualTime = actual_time
    report.desiredTimeFeasible = desired_feasible
    report.autoScaled = bool(actual_time > float(options.desiredTime))
    report.requiredTimeEstimate = required_time
    report.initialRequiredTimeEstimate = initial_required
    report.initialTimeScaleFactor = initial_scale
    report.timeScaleFactor = actual_time / float(options.desiredTime)
    report.autoScaleIterations = iterations
    report.autoScaleConverged = bool(metrics.velocityFeasible and metrics.accelerationFeasible)
    report.velocityLimits = options.velocityLimits
    report.accelerationLimits = options.accelerationLimits
    report.maximumVelocityPerJoint = metrics.maximumVelocityPerJoint
    report.maximumAccelerationPerJoint = metrics.maximumAccelerationPerJoint
    report.maximumVelocityRatio = metrics.maximumVelocityRatio
    report.maximumAccelerationRatio = metrics.maximumAccelerationRatio
    report.velocityFeasible = metrics.velocityFeasible
    report.accelerationFeasible = metrics.accelerationFeasible
    report.desiredMaximumVelocityRatio = desired_metrics.maximumVelocityRatio
    report.desiredMaximumAccelerationRatio = desired_metrics.maximumAccelerationRatio
    report.collisionFree = bool(collision_free)
    report.collisionReport = collision_report
    report.startPositionError = start_position_error
    report.goalPositionError = goal_position_error
    report.startVelocityError = start_velocity_error
    report.goalVelocityError = goal_velocity_error
    report.startAccelerationError = start_acceleration_error
    report.goalAccelerationError = goal_acceleration_error
    report.boundaryConditionsSatisfied = boundary_valid
    report.isUniformTime = True
    report.isFeasible = bool(
        metrics.velocityFeasible
        and metrics.accelerationFeasible
        and collision_free
        and boundary_valid
    )
    return trajectory, report


trajectoryTimeParameterization = trajectory_time_parameterization
