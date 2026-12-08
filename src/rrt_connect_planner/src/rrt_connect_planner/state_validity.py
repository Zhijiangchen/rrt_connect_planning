#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单关节状态有效性检查。

对应 MATLAB：
    RRT_StateValid.m

职责边界：

    本文件负责：
        1. 关节向量维数；
        2. NaN/Inf；
        3. 安全规划关节限位；
        4. 调用碰撞后端；
        5. 把后端结果分类成统一 reason。

    collision_backend.py 负责：
        自碰撞、环境碰撞、允许安装接触和最小距离。

返回：
    is_valid, detail

Python 索引说明：
    detail.invalidJointIndex 使用 Python 0-based 索引。
    为便于与 MATLAB 日志对照，额外提供 invalidJointNumber（1-based）。
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .config_node import ConfigNode


def _empty_detail():
    detail = ConfigNode()
    detail.reason = ""
    detail.q = np.zeros(0, dtype=float)
    detail.invalidJointIndex = np.zeros(0, dtype=int)
    detail.invalidJointNumber = np.zeros(0, dtype=int)
    detail.dimensionMismatch = False
    detail.nonFiniteConfiguration = False
    detail.jointLimitViolation = False
    detail.selfCollision = False
    detail.environmentCollision = False
    detail.safetyDistanceViolation = False
    detail.minimumSelfDistance = float("inf")
    detail.minimumEnvironmentDistance = float("inf")
    detail.backendResult = None
    detail.exceptionMessage = ""
    detail.exceptionIdentifier = ""
    detail.lowerViolation = np.zeros(0, dtype=bool)
    detail.upperViolation = np.zeros(0, dtype=bool)
    detail.collidingSelfPairs = []
    detail.collidingEnvironmentPairs = []
    detail.allowedBaseContactPairsRemoved = []
    detail.environmentCollisionMask = np.zeros(
        (0, 0),
        dtype=bool,
    )
    return detail


def _backend_field(backend_result, name, default):
    if isinstance(backend_result, dict):
        return backend_result.get(name, default)
    return getattr(backend_result, name, default)


def rrt_state_valid(
    q,
    obstacle,
    backend_callback=None,
):
    """
    检查单个关节状态。

    backend_callback 仅用于测试或替换后端。默认调用：
        collision_backend_check(q, obstacle)
    """
    is_valid = False
    detail = _empty_detail()

    q = np.asarray(q, dtype=float).reshape(-1)
    detail.q = q.copy()

    if hasattr(obstacle, "statistics"):
        obstacle.statistics.stateChecks = int(
            obstacle.statistics.stateChecks
        ) + 1

    # 1. 维度检查。
    if q.size != int(obstacle.nq):
        detail.reason = "configuration_dimension_mismatch"
        detail.dimensionMismatch = True
        return is_valid, detail

    # 2. NaN / Inf。
    if not np.all(np.isfinite(q)):
        detail.reason = "configuration_contains_nan_or_inf"
        detail.nonFiniteConfiguration = True
        return is_valid, detail

    # 3. 安全规划关节限位。
    tolerance = 1.0e-10
    q_min = np.asarray(
        obstacle.qMin,
        dtype=float,
    ).reshape(-1)
    q_max = np.asarray(
        obstacle.qMax,
        dtype=float,
    ).reshape(-1)

    below_minimum = q < q_min - tolerance
    above_maximum = q > q_max + tolerance
    invalid_mask = np.logical_or(
        below_minimum,
        above_maximum,
    )

    if np.any(invalid_mask):
        invalid_indices = np.where(
            invalid_mask
        )[0].astype(int)

        detail.reason = "joint_limit_violation"
        detail.jointLimitViolation = True
        detail.invalidJointIndex = invalid_indices
        detail.invalidJointNumber = invalid_indices + 1
        detail.lowerViolation = below_minimum
        detail.upperViolation = above_maximum
        return is_valid, detail

    # 4. 碰撞后端。
    if backend_callback is None:
        from .collision_backend import (
            collision_backend_check,
        )
        backend_callback = collision_backend_check

    try:
        backend_result = backend_callback(
            q.copy(),
            obstacle,
        )
    except TypeError:
        # 兼容测试回调 callback(q)。
        try:
            backend_result = backend_callback(
                q.copy()
            )
        except Exception as exc:
            detail.reason = "collision_backend_exception"
            detail.exceptionMessage = str(exc)
            detail.exceptionIdentifier = (
                "{}.{}".format(
                    exc.__class__.__module__,
                    exc.__class__.__name__,
                )
            )
            return is_valid, detail
    except Exception as exc:
        detail.reason = "collision_backend_exception"
        detail.exceptionMessage = str(exc)
        detail.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        return is_valid, detail

    detail.backendResult = backend_result

    # 透传后端诊断。
    detail.collidingSelfPairs = list(
        _backend_field(
            backend_result,
            "collidingSelfPairs",
            [],
        )
    )
    detail.collidingEnvironmentPairs = list(
        _backend_field(
            backend_result,
            "collidingEnvironmentPairs",
            [],
        )
    )
    detail.allowedBaseContactPairsRemoved = list(
        _backend_field(
            backend_result,
            "allowedBaseContactPairsRemoved",
            [],
        )
    )
    detail.environmentCollisionMask = np.asarray(
        _backend_field(
            backend_result,
            "environmentCollisionMask",
            np.zeros((0, 0), dtype=bool),
        ),
        dtype=bool,
    )

    backend_success = bool(
        _backend_field(
            backend_result,
            "success",
            False,
        )
    )

    if not backend_success:
        detail.reason = "collision_backend_failed"
        detail.exceptionMessage = str(
            _backend_field(
                backend_result,
                "exceptionMessage",
                "",
            )
        )
        detail.exceptionIdentifier = str(
            _backend_field(
                backend_result,
                "exceptionIdentifier",
                "",
            )
        )
        return is_valid, detail

    # 5. 复制碰撞结果。
    detail.selfCollision = bool(
        _backend_field(
            backend_result,
            "selfCollision",
            False,
        )
    )
    detail.environmentCollision = bool(
        _backend_field(
            backend_result,
            "environmentCollision",
            False,
        )
    )
    detail.safetyDistanceViolation = bool(
        _backend_field(
            backend_result,
            "safetyDistanceViolation",
            False,
        )
    )
    detail.minimumSelfDistance = float(
        _backend_field(
            backend_result,
            "minimumSelfDistance",
            float("inf"),
        )
    )
    detail.minimumEnvironmentDistance = float(
        _backend_field(
            backend_result,
            "minimumEnvironmentDistance",
            float("inf"),
        )
    )

    # 6. 分类失败原因。
    if detail.selfCollision:
        detail.reason = "self_collision"
        return is_valid, detail

    if detail.environmentCollision:
        detail.reason = "environment_collision"
        return is_valid, detail

    if detail.safetyDistanceViolation:
        detail.reason = "safety_distance_violation"
        return is_valid, detail

    # 7. 有效状态。
    is_valid = True
    detail.reason = "valid"
    return is_valid, detail


# MATLAB 名称兼容别名。
RRT_StateValid = rrt_state_valid
