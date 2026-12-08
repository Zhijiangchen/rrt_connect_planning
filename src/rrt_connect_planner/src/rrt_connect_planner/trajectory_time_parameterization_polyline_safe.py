#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对严格认证折线路径逐边使用五次静止起停时间律。

对应 MATLAB：
    trajectory_time_parameterization_polyline_safe.m

每一段：
    q(t) = q_i + (q_{i+1}-q_i) * h(tau)
    h(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5

因此每个位置始终位于原先已经认证的关节空间直边上，不会在路径拐点处
切角。每个折线节点处速度和加速度都为零。
"""

from __future__ import absolute_import, division, print_function

import math

import numpy as np

from .config_node import ConfigNode


def _get(data, name, default=None):
    if isinstance(data, dict):
        return data.get(name, default)
    return getattr(data, name, default)


def _as_node(options):
    if isinstance(options, ConfigNode):
        return options.copy()
    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)
    raise TypeError("options must be a dict or ConfigNode.")


def _expand_joint_vector(value, nq, name):
    value = np.asarray(value, dtype=float).reshape(-1)
    if value.size == 1:
        value = np.repeat(value, int(nq))
    if (
        value.size != int(nq)
        or not np.all(np.isfinite(value))
        or np.any(value <= 0.0)
    ):
        raise ValueError(
            "{} must be a positive scalar or a finite positive "
            "vector with {} elements.".format(name, nq)
        )
    return value


def _joint_names(cfg, nq):
    names = _get(cfg, "jointNames", None)
    if names is None or len(names) != int(nq):
        return ["joint_{}".format(index + 1) for index in range(int(nq))]
    return [str(name) for name in names]


def trajectory_time_parameterization_polyline_safe(path, cfg, options):
    """将严格认证折线转为固定周期、逐段静止起停的关节轨迹。"""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.size == 0 or not np.all(np.isfinite(path)):
        raise ValueError("path must be a non-empty finite 2-D matrix.")
    if path.shape[0] < 2:
        raise ValueError("path must contain at least two points.")

    nq = int(path.shape[1])
    if nq != int(cfg.nq):
        raise ValueError("path columns must equal cfg.nq.")

    options = _as_node(options)
    required = [
        "desiredTime",
        "sampleTime",
        "velocityLimits",
        "accelerationLimits",
        "timeScaleSafetyFactor",
    ]
    for name in required:
        if not hasattr(options, name):
            raise ValueError("options is missing field '{}'.".format(name))

    sample_time = float(options.sampleTime)
    desired_time = float(options.desiredTime)
    safety_factor = float(options.timeScaleSafetyFactor)
    if not np.isfinite(sample_time) or sample_time <= 0.0:
        raise ValueError("sampleTime must be finite and positive.")
    if not np.isfinite(desired_time) or desired_time <= 0.0:
        raise ValueError("desiredTime must be finite and positive.")
    if not np.isfinite(safety_factor) or safety_factor < 1.0:
        raise ValueError("timeScaleSafetyFactor must be finite and >= 1.")

    velocity_limits = _expand_joint_vector(
        options.velocityLimits, nq, "velocityLimits"
    )
    acceleration_limits = _expand_joint_vector(
        options.accelerationLimits, nq, "accelerationLimits"
    )

    # 删除连续重复点。
    keep = np.concatenate(
        (
            np.asarray([True], dtype=bool),
            np.max(np.abs(np.diff(path, axis=0)), axis=1) > 1.0e-12,
        )
    )
    path = path[keep, :]
    if path.shape[0] < 2:
        raise ValueError("Path length is zero after removing repeated points.")

    delta = np.diff(path, axis=0)
    number_of_segments = int(delta.shape[0])

    # h'(tau)最大值为1.875，|h''(tau)|最大值为10/sqrt(3)。
    velocity_constant = 1.875
    acceleration_constant = 10.0 / math.sqrt(3.0)

    minimum_duration = np.zeros(number_of_segments, dtype=float)
    for segment_index in range(number_of_segments):
        joint_delta = np.abs(delta[segment_index, :])
        velocity_time = velocity_constant * joint_delta / velocity_limits
        acceleration_time = np.sqrt(
            acceleration_constant * joint_delta / acceleration_limits
        )
        minimum_duration[segment_index] = float(
            np.max(
                np.concatenate(
                    (velocity_time, acceleration_time, np.asarray([0.0]))
                )
            )
        )

    minimum_duration_safe = safety_factor * minimum_duration
    segment_intervals = np.maximum(
        1,
        np.ceil(minimum_duration_safe / sample_time).astype(int),
    )

    minimum_feasible_time = float(np.sum(minimum_duration))
    desired_intervals = max(
        number_of_segments,
        int(math.ceil(desired_time / sample_time)),
    )
    extra_intervals = max(0, desired_intervals - int(np.sum(segment_intervals)))

    if extra_intervals > 0:
        length_weight = np.sqrt(np.sum(np.square(delta), axis=1))
        if float(np.sum(length_weight)) <= np.finfo(float).eps:
            length_weight = np.ones(number_of_segments, dtype=float)
        ideal_extra = extra_intervals * length_weight / float(np.sum(length_weight))
        allocated = np.floor(ideal_extra).astype(int)
        remainder = int(extra_intervals - int(np.sum(allocated)))
        if remainder > 0:
            order = np.argsort(-(ideal_extra - allocated), kind="mergesort")
            allocated[order[:remainder]] += 1
        segment_intervals = segment_intervals + allocated

    segment_duration = segment_intervals.astype(float) * sample_time
    total_intervals = int(np.sum(segment_intervals))
    number_of_samples = total_intervals + 1

    time = np.arange(number_of_samples, dtype=float) * sample_time
    position = np.zeros((number_of_samples, nq), dtype=float)
    velocity = np.zeros((number_of_samples, nq), dtype=float)
    acceleration = np.zeros((number_of_samples, nq), dtype=float)

    write_start = 0
    for segment_index in range(number_of_segments):
        intervals = int(segment_intervals[segment_index])
        local_index = np.arange(intervals + 1, dtype=float)
        tau = local_index / float(intervals)

        h = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        hp = 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
        hpp = 60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3

        duration = float(segment_duration[segment_index])
        q0 = path[segment_index, :]
        joint_delta = delta[segment_index, :]

        q_segment = q0.reshape(1, -1) + h.reshape(-1, 1) * joint_delta
        v_segment = (hp / duration).reshape(-1, 1) * joint_delta
        a_segment = (hpp / (duration * duration)).reshape(-1, 1) * joint_delta

        if segment_index == 0:
            source_slice = slice(0, intervals + 1)
        else:
            source_slice = slice(1, intervals + 1)

        count = q_segment[source_slice, :].shape[0]
        rows = slice(write_start, write_start + count)
        position[rows, :] = q_segment[source_slice, :]
        velocity[rows, :] = v_segment[source_slice, :]
        acceleration[rows, :] = a_segment[source_slice, :]
        write_start += count

    if write_start != number_of_samples:
        raise RuntimeError(
            "Internal trajectory row count mismatch: {} vs {}.".format(
                write_start, number_of_samples
            )
        )

    position[0, :] = path[0, :]
    position[-1, :] = path[-1, :]
    velocity[[0, -1], :] = 0.0
    acceleration[[0, -1], :] = 0.0

    maximum_velocity_per_joint = np.max(np.abs(velocity), axis=0)
    maximum_acceleration_per_joint = np.max(np.abs(acceleration), axis=0)
    maximum_velocity_ratio = float(
        np.max(maximum_velocity_per_joint / velocity_limits)
    )
    maximum_acceleration_ratio = float(
        np.max(maximum_acceleration_per_joint / acceleration_limits)
    )

    tolerance = 5.0e-3
    velocity_feasible = bool(maximum_velocity_ratio <= 1.0 + tolerance)
    acceleration_feasible = bool(
        maximum_acceleration_ratio <= 1.0 + tolerance
    )

    trajectory = ConfigNode()
    trajectory.time = time
    trajectory.position = position
    trajectory.velocity = velocity
    trajectory.acceleration = acceleration
    trajectory.q = position.copy()
    trajectory.dq = velocity.copy()
    trajectory.ddq = acceleration.copy()
    trajectory.sampleTime = sample_time
    trajectory.desiredTime = desired_time
    trajectory.actualTime = float(time[-1])
    trajectory.jointNames = _joint_names(cfg, nq)
    trajectory.isUniformTime = True
    trajectory.source = "piecewise_quintic_stop_to_stop_on_certified_edges"

    report = ConfigNode()
    report.timeLaw = "piecewise_quintic_stop_to_stop"
    report.pathInterpolation = "certified_straight_edges"
    report.originalPathPointCount = int(path.shape[0])
    report.uniquePathPointCount = int(path.shape[0])
    report.trajectorySampleCount = int(number_of_samples)
    report.desiredTime = desired_time
    report.actualTime = float(time[-1])
    report.minimumFeasibleTime = minimum_feasible_time
    report.requiredTimeEstimate = float(np.sum(minimum_duration_safe))
    report.desiredTimeFeasible = bool(
        desired_time + sample_time >= minimum_feasible_time
    )
    report.autoScaled = bool(report.actualTime > desired_time + sample_time)
    report.autoScaleIterations = 0
    report.autoScaleConverged = bool(
        velocity_feasible and acceleration_feasible
    )
    report.velocityLimits = velocity_limits
    report.accelerationLimits = acceleration_limits
    report.maximumVelocityPerJoint = maximum_velocity_per_joint
    report.maximumAccelerationPerJoint = maximum_acceleration_per_joint
    report.maximumVelocityRatio = maximum_velocity_ratio
    report.maximumAccelerationRatio = maximum_acceleration_ratio
    report.velocityFeasible = velocity_feasible
    report.accelerationFeasible = acceleration_feasible
    report.collisionFree = True
    report.collisionReport = ConfigNode.from_mapping(
        {
            "reason": "reused_strict_polyline_edge_validation",
            "timedOut": False,
            "elapsedTime": 0.0,
        }
    )
    report.boundaryConditionsSatisfied = True
    report.isUniformTime = True
    report.isFeasible = bool(velocity_feasible and acceleration_feasible)
    report.segmentDuration = segment_duration
    report.segmentIntervals = segment_intervals
    return trajectory, report


# MATLAB名称兼容。
trajectoryTimeParameterizationPolylineSafe = (
    trajectory_time_parameterization_polyline_safe
)
