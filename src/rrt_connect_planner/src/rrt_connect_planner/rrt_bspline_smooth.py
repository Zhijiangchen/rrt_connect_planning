# -*- coding: utf-8 -*-
"""全局弦长参数化 B 样条平滑，独立于其他 RRT 实现。"""
from __future__ import absolute_import, division, print_function
import numpy as np
from .config_node import ConfigNode
from .path_validation import rrt_validate_path


def _expand_positive_step(value, nq, name):
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size == 1:
        arr = np.repeat(arr, nq)
    if arr.size != nq or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("{} must be a positive scalar or nq-vector.".format(name))
    return arr


def _densify(path, max_joint_step):
    dense = [path[0, :].copy()]
    for i in range(path.shape[0] - 1):
        q0, q1 = path[i, :], path[i + 1, :]
        segments = max(1, int(np.max(np.ceil(np.abs(q1 - q0) / max_joint_step))))
        for k in range(1, segments + 1):
            dense.append(q0 + (float(k) / segments) * (q1 - q0))
    return np.vstack(dense)


def _resample_polyline(path, number_of_points):
    if path.shape[0] == 1:
        return np.repeat(path, number_of_points, axis=0)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    keep = np.concatenate(([True], np.diff(cumulative) > 1.0e-14))
    path, cumulative = path[keep, :], cumulative[keep]
    if cumulative[-1] <= 1.0e-14:
        return np.repeat(path[0:1, :], number_of_points, axis=0)
    cumulative = cumulative / cumulative[-1]
    target = np.linspace(0.0, 1.0, number_of_points)
    result = np.zeros((number_of_points, path.shape[1]))
    for k, u in enumerate(target):
        if u <= 0.0: result[k, :] = path[0, :]; continue
        if u >= 1.0: result[k, :] = path[-1, :]; continue
        left = int(np.searchsorted(cumulative, u, side="right") - 1)
        right = left + 1
        alpha = (u - cumulative[left]) / (cumulative[right] - cumulative[left])
        result[k, :] = (1.0 - alpha) * path[left, :] + alpha * path[right, :]
    return result


def _cox_de_boor(parameters, degree, knots, control_count):
    basis = np.zeros((len(parameters), control_count), dtype=float)
    tol = 1.0e-14
    for sample_index, u in enumerate(parameters):
        if abs(u - knots[-1]) <= tol:
            basis[sample_index, -1] = 1.0
            continue
        work = np.zeros((control_count + degree, degree + 1), dtype=float)
        for i in range(control_count + degree):
            if knots[i] <= u < knots[i + 1]:
                work[i, 0] = 1.0
        for current_degree in range(1, degree + 1):
            last = control_count + degree - current_degree
            for i in range(last):
                ld = knots[i + current_degree] - knots[i]
                rd = knots[i + current_degree + 1] - knots[i + 1]
                lt = 0.0 if abs(ld) <= tol else (u - knots[i]) / ld * work[i, current_degree - 1]
                rt = 0.0 if abs(rd) <= tol else (knots[i + current_degree + 1] - u) / rd * work[i + 1, current_degree - 1]
                work[i, current_degree] = lt + rt
        basis[sample_index, :] = work[:control_count, degree]
    return basis


def _path_length(path, weight):
    if path.shape[0] < 2: return 0.0
    return float(np.sum(np.sqrt(np.sum(np.diff(path, axis=0) ** 2 * weight, axis=1))))


def _reversal_counts(path):
    delta = np.diff(path, axis=0)
    counts = np.zeros(path.shape[1], dtype=int)
    for j in range(path.shape[1]):
        signs = np.sign(delta[:, j])
        signs[np.abs(delta[:, j]) <= 1.0e-8] = 0
        signs = signs[signs != 0]
        if signs.size >= 2:
            counts[j] = int(np.count_nonzero(np.diff(signs) != 0))
    return counts


def _loop_guard(source, curve, weight, options):
    source_length = _path_length(source, weight)
    curve_length = _path_length(curve, weight)
    ratio = curve_length / max(source_length, np.finfo(float).eps)
    source_rev = _reversal_counts(source)
    curve_rev = _reversal_counts(curve)
    added = np.maximum(0, curve_rev - source_rev)
    segment_lengths = np.sqrt(np.sum(np.diff(curve, axis=0) ** 2 * weight, axis=1))
    arc = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    min_sep = max(0.05 * curve_length, 4.0 * float(options.nonlocalRepeatTolerance))
    repeat = False
    for i in range(curve.shape[0] - 1):
        candidates = np.where(arc - arc[i] >= min_sep)[0]
        if candidates.size == 0: continue
        first = int(candidates[0])
        distances = np.sqrt(np.sum((curve[first:, :] - curve[i, :]) ** 2 * weight, axis=1))
        if np.any(distances < float(options.nonlocalRepeatTolerance)):
            repeat = True; break
    valid = ratio <= float(options.maximumLengthRatio) + 1e-12 and np.all(added == 0) and not repeat
    return valid, ConfigNode.from_mapping({
        "sourceLength": source_length, "curveLength": curve_length,
        "lengthRatio": ratio, "maximumLengthRatio": float(options.maximumLengthRatio),
        "sourceReversalCountPerJoint": source_rev, "curveReversalCountPerJoint": curve_rev,
        "addedReversalCountPerJoint": added, "nonlocalRepeatDetected": repeat,
        "nonlocalRepeatTolerance": float(options.nonlocalRepeatTolerance),
        "minimumArcSeparation": min_sep, "valid": bool(valid),
    })


def rrt_bspline_smooth(p_short, obstacle, number_of_samples=300, degree=3,
                       control_point_step=np.deg2rad(10.0),
                       max_validation_time=float("inf"), guard_options=None):
    path = np.asarray(p_short, dtype=float)
    if path.ndim != 2 or path.shape[0] < 2: raise ValueError("p_short needs at least two rows.")
    if path.shape[1] != int(obstacle.nq): raise ValueError("p_short column count must equal obstacle.nq.")
    if not np.all(np.isfinite(path)): raise ValueError("p_short contains NaN/Inf.")
    if int(degree) not in (3, 5): raise ValueError("degree must be 3 or 5.")
    if int(number_of_samples) < 2: raise ValueError("number_of_samples must be >=2.")
    if max_validation_time <= 0: raise ValueError("max_validation_time must be positive.")
    options = ConfigNode.from_mapping(guard_options or {})
    if not hasattr(options, "maximumLengthRatio"): options.maximumLengthRatio = 1.05
    if not hasattr(options, "nonlocalRepeatTolerance"): options.nonlocalRepeatTolerance = 0.0025
    nq = path.shape[1]
    step = _expand_positive_step(control_point_step, nq, "control_point_step")
    degree = int(degree); order = degree + 1
    control = _densify(path, step)
    if control.shape[0] < order: control = _resample_polyline(control, order)
    count = control.shape[0]
    internal_count = count - degree - 1
    weight = np.asarray(getattr(obstacle, "Weight", obstacle.weight), dtype=float).reshape(-1)
    if internal_count > 0:
        seg = np.sqrt(np.sum(np.diff(control, axis=0) ** 2 * weight, axis=1))
        cp = np.concatenate(([0.0], np.cumsum(seg)))
        cp = np.linspace(0.0, 1.0, count) if cp[-1] <= np.finfo(float).eps else cp / cp[-1]
        internal = [float(np.mean(cp[k + 1:k + degree + 1])) for k in range(internal_count)]
    else:
        internal = []
    knots = np.asarray([0.0] * order + internal + [1.0] * order, dtype=float)
    if knots.size != count + degree + 1: raise RuntimeError("Knot vector length mismatch.")
    sample_count = max(int(round(number_of_samples)), 2 * count)
    parameter = np.linspace(0.0, 1.0, sample_count)
    basis = _cox_de_boor(parameter, degree, knots, count)
    smooth = np.dot(basis, control)
    smooth[0, :], smooth[-1, :] = path[0, :], path[-1, :]
    unity_error = float(np.max(np.abs(np.sum(basis, axis=1) - 1.0)))
    min_basis = float(np.min(basis))
    basis_valid = unity_error <= 1e-10 and min_basis >= -1e-12
    start_error = float(np.max(np.abs(smooth[0, :] - path[0, :])))
    goal_error = float(np.max(np.abs(smooth[-1, :] - path[-1, :])))
    endpoint_valid = start_error <= 1e-12 and goal_error <= 1e-12
    qmin = np.asarray(obstacle.qMin, dtype=float).reshape(-1)
    qmax = np.asarray(obstacle.qMax, dtype=float).reshape(-1)
    limit_valid = bool(np.all(smooth >= qmin - 1e-12) and np.all(smooth <= qmax + 1e-12))
    if basis_valid and endpoint_valid and limit_valid:
        path_valid, validation = rrt_validate_path(smooth, obstacle, max_validation_time)
    else:
        path_valid = False
        validation = ConfigNode.from_mapping({"reason":"bspline_prevalidation_failed", "failedEdgeIndex":float("nan"), "checkedEdges":0, "numberOfCheckedStates":0})
    loop_free, loop_report = _loop_guard(path, smooth, weight, options)
    if path_valid and not loop_free:
        path_valid = False; validation.reason = "bspline_loop_or_winding_guard_failed"
    model = ConfigNode.from_mapping({
        "degree": degree, "order": order, "knots": knots, "controlPoints": control,
        "parameter": parameter, "basisMatrix": basis, "sampledCurve": smooth,
        "source": "global_chord_length_clamped_cubic_bspline", "continuity": "C2",
    })
    report = ConfigNode.from_mapping({
        "degree": degree, "order": order, "controlPointCount": count,
        "originalSplineSampleCount": smooth.shape[0], "outputSampleCount": smooth.shape[0],
        "partitionOfUnityError": unity_error, "minimumBasisValue": min_basis,
        "basisValid": basis_valid, "startError": start_error, "goalError": goal_error,
        "endpointValid": endpoint_valid, "jointLimitValid": limit_valid,
        "pathValid": bool(path_valid), "continuity": "C2", "loopFree": bool(loop_free),
        "loopReport": loop_report,
        "valid": bool(basis_valid and endpoint_valid and limit_valid and path_valid and loop_free),
        "validation": validation,
        "maximumAdjacentJointStep": float(np.max(np.abs(np.diff(smooth, axis=0)))) if smooth.shape[0] >= 2 else 0.0,
    })
    return smooth, model, report

RRT_BSplineSmooth = rrt_bspline_smooth
