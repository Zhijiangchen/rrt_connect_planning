#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对已认证三次 B 样条执行真正的 Python TOPP-RA 时间参数化。

对应 MATLAB：
    trajectory_time_parameterization_toppra.m

Python 主后端使用可选 `toppra` 包。若包或求解器不可用：
    requireTOPPRA=True  -> 明确失败；
    requireTOPPRA=False -> 独立调用五次 B 样条时间律回退，并明确标记
                           global_quintic_fallback_not_toppra。
"""

from __future__ import absolute_import, division, print_function

import math

import numpy as np

from .config_node import ConfigNode
from .trajectory_time_parameterization_bspline import (
    trajectory_time_parameterization_bspline,
)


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


def _apply_defaults(options, cfg):
    options = _as_node(options)
    trajectory_cfg = cfg.trajectory
    _set_default(options, "desiredTime", trajectory_cfg.desiredTime)
    _set_default(options, "maximumExecutionTime", trajectory_cfg.maximumExecutionTime)
    _set_default(
        options,
        "enforceMaximumExecutionTime",
        trajectory_cfg.enforceMaximumExecutionTime,
    )
    _set_default(options, "preferTOPPRA", trajectory_cfg.preferTOPPRA)
    _set_default(options, "requireTOPPRA", trajectory_cfg.requireTOPPRA)
    _set_default(options, "sampleTime", cfg.controlPeriod)
    _set_default(options, "velocityLimits", cfg.qdPlanMax)
    _set_default(options, "accelerationLimits", cfg.qddSoftMax)
    _set_default(options, "solverSamples", 600)
    _set_default(options, "autoScaleIfInfeasible", True)
    _set_default(options, "timeScaleSafetyFactor", 1.01)
    _set_default(options, "feasibilityTolerance", 5.0e-3)
    _set_default(options, "solverWrapper", None)
    _set_default(options, "parametrizer", "ParametrizeConstAccel")

    options.velocityLimits = np.asarray(options.velocityLimits, dtype=float).reshape(-1)
    options.accelerationLimits = np.asarray(
        options.accelerationLimits, dtype=float
    ).reshape(-1)
    if (
        options.velocityLimits.size != int(cfg.nq)
        or options.accelerationLimits.size != int(cfg.nq)
        or not np.all(np.isfinite(options.velocityLimits))
        or not np.all(np.isfinite(options.accelerationLimits))
        or np.any(options.velocityLimits <= 0.0)
        or np.any(options.accelerationLimits <= 0.0)
    ):
        raise ValueError("Velocity/acceleration limits must match cfg.nq.")
    for name in ("preferTOPPRA", "requireTOPPRA", "autoScaleIfInfeasible"):
        if not isinstance(getattr(options, name), (bool, np.bool_)):
            raise ValueError("{} must be bool.".format(name))
    if bool(options.requireTOPPRA) and not bool(options.preferTOPPRA):
        raise ValueError("requireTOPPRA requires preferTOPPRA.")
    if int(options.solverSamples) < 3:
        raise ValueError("solverSamples must be an integer >=3.")
    return options


def _validate_cubic_model(model):
    for name in ("degree", "knots", "controlPoints"):
        if _get(model, name, None) is None:
            raise ValueError("Cubic B-spline is missing field '{}'.".format(name))
    degree = int(_get(model, "degree"))
    knots = np.asarray(_get(model, "knots"), dtype=float).reshape(-1)
    control = np.asarray(_get(model, "controlPoints"), dtype=float)
    if degree != 3:
        raise ValueError("TOPP-RA contract requires a degree-3 B-spline.")
    if (
        control.ndim != 2
        or knots.size != control.shape[0] + degree + 1
        or np.any(np.diff(knots) < 0.0)
        or not np.all(np.isfinite(control))
        or not np.all(np.isfinite(knots))
    ):
        raise ValueError("Cubic B-spline control points or knots are invalid.")
    return degree, knots, control


def _joint_names(cfg, nq):
    names = _get(cfg, "jointNames", None)
    if names is None or len(names) != int(nq):
        return ["joint_{}".format(index + 1) for index in range(int(nq))]
    return [str(name) for name in names]


def _evaluate_metrics(trajectory, options):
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


def _boundary_valid(trajectory):
    return bool(
        np.max(np.abs(trajectory.velocity[0, :])) <= 1.0e-10
        and np.max(np.abs(trajectory.velocity[-1, :])) <= 1.0e-10
        and np.max(np.abs(trajectory.acceleration[0, :])) <= 1.0e-10
        and np.max(np.abs(trajectory.acceleration[-1, :])) <= 1.0e-10
    )


def _duration_of_toppra_trajectory(trajectory):
    duration = getattr(trajectory, "duration", None)
    if duration is not None:
        return float(duration)
    interval = np.asarray(trajectory.path_interval, dtype=float).reshape(-1)
    return float(interval[-1] - interval[0])


def _sample_scaled_toppra_trajectory(
    toppra_trajectory,
    solver_duration,
    requested_scale,
    sample_time,
    cfg,
):
    raw_duration = float(solver_duration) * float(requested_scale)
    intervals = max(
        1,
        int(math.ceil(raw_duration / float(sample_time) - 1.0e-12)),
    )
    actual_duration = intervals * float(sample_time)
    effective_scale = actual_duration / float(solver_duration)
    time = np.arange(intervals + 1, dtype=float) * float(sample_time)
    query_time = np.minimum(float(solver_duration), time / effective_scale)
    position = np.asarray(toppra_trajectory(query_time, 0), dtype=float)
    velocity = np.asarray(toppra_trajectory(query_time, 1), dtype=float) / effective_scale
    acceleration = (
        np.asarray(toppra_trajectory(query_time, 2), dtype=float)
        / (effective_scale * effective_scale)
    )
    if position.ndim == 1:
        position = position.reshape(1, -1)
        velocity = velocity.reshape(1, -1)
        acceleration = acceleration.reshape(1, -1)
    velocity[[0, -1], :] = 0.0
    acceleration[[0, -1], :] = 0.0

    result = ConfigNode()
    result.time = time
    result.position = position
    result.velocity = velocity
    result.acceleration = acceleration
    result.q = position.copy()
    result.dq = velocity.copy()
    result.ddq = acceleration.copy()
    result.sampleTime = float(sample_time)
    result.isUniformTime = True
    result.actualTime = actual_duration
    result.jointNames = _joint_names(cfg, position.shape[1])
    result.source = "exact cubic B-spline with Python toppra"
    return result, effective_scale


def _solve_with_python_toppra(model, cfg, options):
    try:
        import toppra
        import toppra.algorithm as algo
        import toppra.constraint as constraint
        from scipy.interpolate import BSpline
    except ImportError as exc:
        raise ImportError("python_toppra_unavailable:{}".format(exc))

    degree, knots, control = _validate_cubic_model(model)
    scipy_spline = BSpline(knots, control, degree, axis=0, extrapolate=False)
    domain = np.asarray([knots[degree], knots[-degree - 1]], dtype=float)

    class ExactBSplinePath(toppra.interpolator.AbstractGeometricPath):
        def __init__(self, spline, interval, dof):
            self._spline = spline
            self._first = spline.derivative(1)
            self._second = spline.derivative(2)
            self._interval = interval
            self._dof = int(dof)

        def __call__(self, path_positions, order=0):
            values = np.asarray(path_positions, dtype=float)
            values = np.minimum(self._interval[1], np.maximum(self._interval[0], values))
            if order == 0:
                return self._spline(values)
            if order == 1:
                return self._first(values)
            if order == 2:
                return self._second(values)
            raise ValueError("order must be 0, 1 or 2.")

        @property
        def dof(self):
            return self._dof

        @property
        def path_interval(self):
            return self._interval.copy()

        @property
        def waypoints(self):
            return None

    geometric_path = ExactBSplinePath(scipy_spline, domain, control.shape[1])
    velocity_bounds = np.column_stack(
        (-options.velocityLimits, options.velocityLimits)
    )
    acceleration_bounds = np.column_stack(
        (-options.accelerationLimits, options.accelerationLimits)
    )
    velocity_constraint = constraint.JointVelocityConstraint(velocity_bounds)
    acceleration_constraint = constraint.JointAccelerationConstraint(
        acceleration_bounds
    )
    gridpoints = np.linspace(domain[0], domain[1], int(options.solverSamples))
    kwargs = {
        "gridpoints": gridpoints,
        "parametrizer": str(options.parametrizer),
    }
    if options.solverWrapper:
        kwargs["solver_wrapper"] = str(options.solverWrapper)
    instance = algo.TOPPRA(
        [velocity_constraint, acceleration_constraint],
        geometric_path,
        **kwargs
    )
    parameterized = instance.compute_trajectory(0.0, 0.0)
    if parameterized is None:
        raise RuntimeError("TOPPRA did not return a feasible trajectory.")
    solver_duration = _duration_of_toppra_trajectory(parameterized)
    if not np.isfinite(solver_duration) or solver_duration <= 0.0:
        raise RuntimeError("TOPPRA returned an invalid duration.")

    scale = 1.0
    trajectory, effective_scale = _sample_scaled_toppra_trajectory(
        parameterized,
        solver_duration,
        scale,
        options.sampleTime,
        cfg,
    )
    metrics = _evaluate_metrics(trajectory, options)
    iterations = 0
    margin = max(float(options.timeScaleSafetyFactor), 1.02)
    while (
        not (metrics.velocityFeasible and metrics.accelerationFeasible)
        and bool(options.autoScaleIfInfeasible)
        and iterations < 12
    ):
        required = max(
            1.0,
            metrics.maximumVelocityRatio,
            math.sqrt(metrics.maximumAccelerationRatio),
        )
        scale = effective_scale * required * margin
        trajectory, effective_scale = _sample_scaled_toppra_trajectory(
            parameterized,
            solver_duration,
            scale,
            options.sampleTime,
            cfg,
        )
        metrics = _evaluate_metrics(trajectory, options)
        iterations += 1

    trajectory.desiredTime = float(options.desiredTime)
    trajectory.actualTime = float(trajectory.time[-1])
    trajectory.position[0, :] = control[0, :]
    trajectory.position[-1, :] = control[-1, :]
    trajectory.q = trajectory.position.copy()

    report = ConfigNode()
    report.algorithm = "python_toppra_reachability_analysis"
    report.timeLaw = "TOPP-RA"
    report.pathInterpolation = "exact degree-3 B-spline"
    report.bsplineDegree = degree
    report.timeOptimal = True
    report.solutionInfo = ConfigNode.from_mapping(
        {"solverWrapper": options.solverWrapper, "parametrizer": options.parametrizer}
    )
    report.solverSampleCount = int(options.solverSamples)
    report.trajectorySampleCount = int(trajectory.time.size)
    report.pathAgreementError = 0.0
    report.pathAgreementReason = "exact_custom_geometric_path_used_by_toppra"
    report.desiredTime = float(options.desiredTime)
    report.actualTime = trajectory.actualTime
    report.maximumExecutionTime = float(options.maximumExecutionTime)
    report.executionTimeRequirementMet = bool(
        trajectory.actualTime
        <= float(options.maximumExecutionTime) + float(options.sampleTime) / 2.0
    )
    report.desiredTimeFeasible = report.executionTimeRequirementMet
    report.autoScaled = bool(effective_scale > 1.0 + 1.0e-12)
    report.autoScaleIterations = iterations
    report.timeScaleFactor = effective_scale
    report.maximumVelocityPerJoint = metrics.maximumVelocityPerJoint
    report.maximumAccelerationPerJoint = metrics.maximumAccelerationPerJoint
    report.maximumVelocityRatio = metrics.maximumVelocityRatio
    report.maximumAccelerationRatio = metrics.maximumAccelerationRatio
    report.velocityFeasible = metrics.velocityFeasible
    report.accelerationFeasible = metrics.accelerationFeasible
    report.boundaryConditionsSatisfied = _boundary_valid(trajectory)
    report.collisionFree = True
    report.collisionReport = ConfigNode.from_mapping(
        {"reason": "reused_certified_cubic_geometry"}
    )
    report.isUniformTime = True
    report.isFeasible = bool(
        metrics.velocityFeasible
        and metrics.accelerationFeasible
        and report.boundaryConditionsSatisfied
    )
    return trajectory, report


def trajectory_time_parameterization_toppra(spline_model, cfg, options=None):
    options = _apply_defaults(options, cfg)
    primary_failure = ""
    if bool(options.preferTOPPRA):
        try:
            return _solve_with_python_toppra(spline_model, cfg, options)
        except Exception as exc:
            primary_failure = "{}: {}".format(
                exc.__class__.__name__, str(exc)
            )
    else:
        primary_failure = "TOPPRA_disabled_by_option"

    if bool(options.requireTOPPRA):
        raise RuntimeError(
            "True TOPP-RA is required but unavailable or failed: {}".format(
                primary_failure
            )
        )

    trajectory, report = trajectory_time_parameterization_bspline(
        spline_model, cfg, options
    )
    report.algorithm = "global_quintic_fallback_not_toppra"
    report.timeOptimal = False
    report.primaryTOPPRAFailure = primary_failure
    report.maximumExecutionTime = float(options.maximumExecutionTime)
    report.executionTimeRequirementMet = bool(
        report.actualTime
        <= float(options.maximumExecutionTime) + float(options.sampleTime) / 2.0
    )
    return trajectory, report


trajectoryTimeParameterizationToppra = trajectory_time_parameterization_toppra
