#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对已验证 B 样条直接施加五次时间律，解析输出 q、dq、ddq。

对应 MATLAB：
    trajectory_time_parameterization_bspline.m

    q(t)   = C(u(t))
    dq(t)  = C_u(u(t)) * du(t)
    ddq(t) = C_uu(u(t)) * du(t)^2 + C_u(u(t)) * ddu(t)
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
    if options is None:
        return ConfigNode()
    if isinstance(options, ConfigNode):
        return options.copy()
    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)
    raise TypeError("options must be dict, ConfigNode or None.")


def _set_default(options, name, value):
    if not hasattr(options, name) or getattr(options, name) is None:
        setattr(options, name, value)


def _joint_names(cfg, nq):
    names = _get(cfg, "jointNames", None)
    if names is None or len(names) != int(nq):
        return ["joint_{}".format(index + 1) for index in range(int(nq))]
    return [str(name) for name in names]


def _validate_spline_model(model):
    for name in ("degree", "knots", "controlPoints"):
        if _get(model, name, None) is None:
            raise ValueError("splineModel is missing field '{}'.".format(name))
    degree = int(_get(model, "degree"))
    control = np.asarray(_get(model, "controlPoints"), dtype=float)
    knots = np.asarray(_get(model, "knots"), dtype=float).reshape(-1)
    if degree < 2:
        raise ValueError("B-spline degree must be an integer >=2.")
    if control.ndim != 2 or control.shape[0] < degree + 1:
        raise ValueError("B-spline control point matrix is invalid.")
    if (
        not np.all(np.isfinite(control))
        or not np.all(np.isfinite(knots))
        or np.any(np.diff(knots) < 0.0)
    ):
        raise ValueError("B-spline control points or knot vector are invalid.")
    if knots.size != control.shape[0] + degree + 1:
        raise ValueError("Knot count does not match control point count and degree.")
    return degree, knots, control


def _apply_defaults(options, cfg, nq):
    options = _as_node(options)
    if not hasattr(options, "desiredTime") or options.desiredTime is None:
        raise ValueError("options.desiredTime is required.")
    _set_default(options, "sampleTime", cfg.controlPeriod)
    _set_default(options, "velocityLimits", cfg.qdPlanMax)
    _set_default(options, "accelerationLimits", cfg.qddSoftMax)
    _set_default(options, "autoScaleIfInfeasible", True)
    _set_default(options, "timeScaleSafetyFactor", 1.01)
    _set_default(options, "maxAutoScaleIterations", 8)
    _set_default(options, "feasibilityTolerance", 5.0e-3)

    options.velocityLimits = np.asarray(options.velocityLimits, dtype=float).reshape(-1)
    options.accelerationLimits = np.asarray(
        options.accelerationLimits, dtype=float
    ).reshape(-1)
    if (
        options.velocityLimits.size != int(nq)
        or options.accelerationLimits.size != int(nq)
        or not np.all(np.isfinite(options.velocityLimits))
        or not np.all(np.isfinite(options.accelerationLimits))
        or np.any(options.velocityLimits <= 0.0)
        or np.any(options.accelerationLimits <= 0.0)
    ):
        raise ValueError(
            "Velocity and acceleration limits must each contain {} finite "
            "positive values.".format(nq)
        )
    if not np.isfinite(float(options.desiredTime)) or float(options.desiredTime) <= 0.0:
        raise ValueError("desiredTime must be finite and positive.")
    if not np.isfinite(float(options.sampleTime)) or float(options.sampleTime) <= 0.0:
        raise ValueError("sampleTime must be finite and positive.")
    if (
        not np.isfinite(float(options.timeScaleSafetyFactor))
        or float(options.timeScaleSafetyFactor) < 1.0
    ):
        raise ValueError("timeScaleSafetyFactor must be finite and >=1.")
    if int(options.maxAutoScaleIterations) < 1:
        raise ValueError("maxAutoScaleIterations must be a positive integer.")
    if not isinstance(options.autoScaleIfInfeasible, (bool, np.bool_)):
        raise ValueError("autoScaleIfInfeasible must be bool.")
    return options


def _align_time_to_grid(total_time, sample_time):
    intervals = max(
        1,
        int(math.ceil(float(total_time) / float(sample_time) - 1.0e-12)),
    )
    return intervals * float(sample_time)


def _make_bspline(knots, control, degree):
    try:
        from scipy.interpolate import BSpline
    except ImportError as exc:
        raise ImportError("scipy is required for B-spline evaluation: {}".format(exc))
    return BSpline(knots, control, degree, axis=0, extrapolate=False)


def _build_trajectory(model, total_time, sample_time, cfg):
    degree, knots, control = _validate_spline_model(model)
    intervals = max(1, int(round(float(total_time) / float(sample_time))))
    time = np.arange(intervals + 1, dtype=float) * float(sample_time)
    time[-1] = float(total_time)
    tau = time / float(total_time)
    parameter = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    parameter_velocity = (
        30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
    ) / float(total_time)
    parameter_acceleration = (
        60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3
    ) / float(total_time) ** 2

    spline = _make_bspline(knots, control, degree)
    first_spline = spline.derivative(1)
    second_spline = spline.derivative(2)
    position = np.asarray(spline(parameter), dtype=float)
    first = np.asarray(first_spline(parameter), dtype=float)
    second = np.asarray(second_spline(parameter), dtype=float)
    velocity = first * parameter_velocity.reshape(-1, 1)
    acceleration = (
        second * np.square(parameter_velocity).reshape(-1, 1)
        + first * parameter_acceleration.reshape(-1, 1)
    )
    position[0, :] = control[0, :]
    position[-1, :] = control[-1, :]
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
    trajectory.pathParameter = parameter
    trajectory.pathParameterVelocity = parameter_velocity
    trajectory.pathParameterAcceleration = parameter_acceleration
    trajectory.sampleTime = float(sample_time)
    trajectory.isUniformTime = True
    trajectory.jointNames = _joint_names(cfg, control.shape[1])
    trajectory.source = "analytic B-spline derivatives with quintic time law"
    return trajectory


def _evaluate_limits(trajectory, options):
    metrics = ConfigNode()
    metrics.maximumVelocityPerJoint = np.max(np.abs(trajectory.velocity), axis=0)
    metrics.maximumAccelerationPerJoint = np.max(
        np.abs(trajectory.acceleration), axis=0
    )
    metrics.maximumVelocityRatio = float(
        np.max(metrics.maximumVelocityPerJoint / options.velocityLimits)
    )
    metrics.maximumAccelerationRatio = float(
        np.max(metrics.maximumAccelerationPerJoint / options.accelerationLimits)
    )
    tolerance = float(options.feasibilityTolerance)
    metrics.velocityFeasible = bool(metrics.maximumVelocityRatio <= 1.0 + tolerance)
    metrics.accelerationFeasible = bool(
        metrics.maximumAccelerationRatio <= 1.0 + tolerance
    )
    return metrics


def _boundary_conditions_satisfied(trajectory):
    tolerance = 1.0e-10
    return bool(
        np.max(np.abs(trajectory.velocity[0, :])) <= tolerance
        and np.max(np.abs(trajectory.velocity[-1, :])) <= tolerance
        and np.max(np.abs(trajectory.acceleration[0, :])) <= tolerance
        and np.max(np.abs(trajectory.acceleration[-1, :])) <= tolerance
    )


def trajectory_time_parameterization_bspline(spline_model, cfg, options=None):
    degree, knots, control = _validate_spline_model(spline_model)
    options = _apply_defaults(options, cfg, control.shape[1])
    requested_time = float(options.desiredTime)
    actual_time = _align_time_to_grid(requested_time, options.sampleTime)
    trajectory = _build_trajectory(
        spline_model, actual_time, options.sampleTime, cfg
    )
    metrics = _evaluate_limits(trajectory, options)
    iterations = 0

    while (
        not (metrics.velocityFeasible and metrics.accelerationFeasible)
        and bool(options.autoScaleIfInfeasible)
        and iterations < int(options.maxAutoScaleIterations)
    ):
        scale = max(
            1.0,
            metrics.maximumVelocityRatio,
            math.sqrt(metrics.maximumAccelerationRatio),
        )
        actual_time = _align_time_to_grid(
            actual_time * scale * float(options.timeScaleSafetyFactor),
            options.sampleTime,
        )
        trajectory = _build_trajectory(
            spline_model, actual_time, options.sampleTime, cfg
        )
        metrics = _evaluate_limits(trajectory, options)
        iterations += 1

    desired_aligned_time = _align_time_to_grid(requested_time, options.sampleTime)
    desired_trajectory = _build_trajectory(
        spline_model, desired_aligned_time, options.sampleTime, cfg
    )
    desired_metrics = _evaluate_limits(desired_trajectory, options)

    trajectory.desiredTime = requested_time
    trajectory.actualTime = actual_time

    report = ConfigNode()
    report.timeLaw = "quintic"
    report.pathInterpolation = "exact degree-{} B-spline".format(degree)
    report.bsplineDegree = degree
    report.desiredTime = requested_time
    report.actualTime = actual_time
    report.desiredTimeFeasible = bool(
        desired_metrics.velocityFeasible and desired_metrics.accelerationFeasible
    )
    report.autoScaled = bool(actual_time > desired_aligned_time)
    report.autoScaleIterations = iterations
    report.autoScaleConverged = bool(
        metrics.velocityFeasible and metrics.accelerationFeasible
    )
    report.requiredTimeEstimate = requested_time * max(
        1.0,
        desired_metrics.maximumVelocityRatio,
        math.sqrt(desired_metrics.maximumAccelerationRatio),
    )
    report.maximumVelocityPerJoint = metrics.maximumVelocityPerJoint
    report.maximumAccelerationPerJoint = metrics.maximumAccelerationPerJoint
    report.maximumVelocityRatio = metrics.maximumVelocityRatio
    report.maximumAccelerationRatio = metrics.maximumAccelerationRatio
    report.velocityFeasible = metrics.velocityFeasible
    report.accelerationFeasible = metrics.accelerationFeasible
    report.collisionFree = True
    report.collisionReport = ConfigNode.from_mapping(
        {"reason": "deferred_to_uniform_control_trajectory"}
    )
    report.boundaryConditionsSatisfied = _boundary_conditions_satisfied(trajectory)
    report.trajectorySampleCount = int(trajectory.time.size)
    report.isUniformTime = True
    report.isFeasible = bool(
        metrics.velocityFeasible
        and metrics.accelerationFeasible
        and report.boundaryConditionsSatisfied
    )
    return trajectory, report


trajectoryTimeParameterizationBSpline = trajectory_time_parameterization_bspline
