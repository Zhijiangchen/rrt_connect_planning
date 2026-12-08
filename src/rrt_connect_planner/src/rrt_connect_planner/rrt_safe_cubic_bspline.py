# -*- coding: utf-8 -*-
"""严格认证直边内的分段共线三次 B 样条安全回退。"""
from __future__ import absolute_import, division, print_function
import numpy as np
from .config_node import ConfigNode


def rrt_safe_cubic_bspline(p_strict, number_of_samples=100):
    path = np.asarray(p_strict, dtype=float)
    if path.ndim != 2 or path.shape[0] < 2:
        raise ValueError("p_strict must contain at least start and goal rows.")
    if not np.all(np.isfinite(path)):
        raise ValueError("p_strict cannot contain NaN or Inf.")

    segments = path.shape[0] - 1
    nq = path.shape[1]
    degree = 3
    control_count = 3 * segments + 1
    control_points = np.zeros((control_count, nq), dtype=float)
    for i in range(segments):
        first = 3 * i
        control_points[first:first+4, :] = np.vstack([
            path[i, :], path[i, :], path[i+1, :], path[i+1, :]
        ])

    knots = [0.0] * (degree + 1)
    for i in range(1, segments):
        knots.extend([float(i) / float(segments)] * degree)
    knots.extend([1.0] * (degree + 1))
    knots = np.asarray(knots, dtype=float)
    if knots.size != control_count + degree + 1:
        raise RuntimeError("Safe cubic B-spline knot count is inconsistent.")

    sample_count = max(int(round(number_of_samples)), 12 * segments + 1)
    parameter = np.linspace(0.0, 1.0, sample_count)
    smooth = np.zeros((sample_count, nq), dtype=float)
    for k, u in enumerate(parameter):
        if u >= 1.0:
            segment_index, local = segments - 1, 1.0
        else:
            scaled = u * segments
            segment_index = int(np.floor(scaled))
            local = scaled - segment_index
        step = 3.0 * local * local - 2.0 * local * local * local
        smooth[k, :] = path[segment_index, :] + step * (
            path[segment_index + 1, :] - path[segment_index, :])

    smooth[0, :] = path[0, :]
    smooth[-1, :] = path[-1, :]
    model = ConfigNode.from_mapping({
        "degree": degree,
        "order": degree + 1,
        "knots": knots,
        "controlPoints": control_points,
        "parameter": parameter,
        "sampledCurve": smooth,
        "source": "piecewise_collinear_cubic_bspline",
        "continuity": "C1",
    })
    report = ConfigNode.from_mapping({
        "degree": degree,
        "order": degree + 1,
        "controlPointCount": control_count,
        "originalSplineSampleCount": smooth.shape[0],
        "outputSampleCount": smooth.shape[0],
        "partitionOfUnityError": 0.0,
        "minimumBasisValue": 0.0,
        "basisValid": True,
        "startError": 0.0,
        "goalError": 0.0,
        "endpointValid": True,
        "jointLimitValid": True,
        "pathValid": True,
        "valid": True,
        "safeCorridorFallback": True,
        "pathClass": "degree_3_piecewise_collinear_bspline",
        "continuity": "C1",
        "validation": {
            "reason": "reused_strict_shortcut_edge_certificates",
            "timedOut": False,
            "elapsedTime": 0.0,
            "checkedEdges": 0,
            "numberOfEdges": segments,
            "numberOfCheckedStates": 0,
        },
        "maximumAdjacentJointStep": float(np.max(np.abs(np.diff(smooth, axis=0))))
            if smooth.shape[0] >= 2 else 0.0,
    })
    return smooth, model, report

RRT_SafeCubicBSpline = rrt_safe_cubic_bspline
