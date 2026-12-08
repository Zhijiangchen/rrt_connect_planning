# -*- coding: utf-8 -*-
"""
RRT 边离散验证和完整路径验证。

对应 MATLAB：
    RRT_ObstacleFree.m
    RRT_ValidatePath.m

关键合同：

1. 同时使用两种边采样分辨率：
       weightedDistance / validationStep
       abs(delta_q_i) / maxJointStep_i

2. numberOfSegments 取两者和 1 的最大值。

3. maxEdgeSamples 表示完整边上的总采样点数 numberOfSegments+1，
   即使 startAlreadyValid=true 并跳过起点，也不能因此放宽上限。

4. startAlreadyValid 只能在调用者已经使用同一个 obstacle 验证过 qFrom
   时设为 true。

5. 每次检查都支持 maxTime 时间预算，并在 detail/report 中区分：
       碰撞无效
       时间预算耗尽
       样本数过多
"""

from __future__ import absolute_import, division, print_function

import math
import time

import numpy as np

from .config_node import ConfigNode
from .metric import weighted_distance
from .state_validity import rrt_state_valid


def _elapsed(start_time):
    return float(time.time() - start_time)


def _validate_max_time(max_time):
    if (
        not np.isscalar(max_time)
        or np.isnan(float(max_time))
        or float(max_time) <= 0.0
    ):
        raise ValueError(
            "max_time must be a positive scalar; +Inf is allowed."
        )
    return float(max_time)


def _increment_statistic(obstacle, field_name):
    if not hasattr(obstacle, "statistics"):
        return

    current = int(
        getattr(
            obstacle.statistics,
            field_name,
            0,
        )
    )
    setattr(
        obstacle.statistics,
        field_name,
        current + 1,
    )


def _parse_state_response(response):
    if (
        isinstance(response, tuple)
        and len(response) == 2
    ):
        return bool(response[0]), response[1]

    detail = ConfigNode()
    detail.reason = (
        "valid"
        if bool(response)
        else "invalid_state_callback"
    )
    return bool(response), detail


def _check_state(q, obstacle):
    """
    允许测试或特殊调用给 obstacle 配置 stateValidityCallback。
    正式 ObstacleEnvironment 默认走 obstacle.is_state_valid。
    """
    callback = getattr(
        obstacle,
        "stateValidityCallback",
        None,
    )

    if callback is not None:
        return _parse_state_response(
            callback(
                np.asarray(
                    q,
                    dtype=float,
                ).reshape(-1)
            )
        )

    if hasattr(obstacle, "is_state_valid"):
        return _parse_state_response(
            obstacle.is_state_valid(q)
        )

    return rrt_state_valid(
        q,
        obstacle,
    )


def _empty_edge_detail(start_already_valid):
    detail = ConfigNode()
    detail.reason = ""
    detail.qFrom = np.zeros(0, dtype=float)
    detail.qTo = np.zeros(0, dtype=float)
    detail.weightedDistance = float("nan")
    detail.maximumJointDifference = float("nan")
    detail.numberByWeightedDistance = float("nan")
    detail.numberByJointStep = float("nan")
    detail.numberOfSegments = float("nan")
    detail.numberOfCheckedStates = 0
    detail.startStateSkipped = bool(
        start_already_valid
    )

    # 保留 MATLAB 1-based 诊断字段。
    detail.failedSampleIndex = float("nan")

    # 额外提供 Python 0-based 索引。
    detail.failedSamplePythonIndex = float("nan")

    detail.failedAlpha = float("nan")
    detail.failedConfiguration = np.zeros(
        0,
        dtype=float,
    )
    detail.stateDetail = None
    detail.timedOut = False
    detail.elapsedTime = 0.0
    return detail


def _check_state_list(
    states,
    alphas,
    obstacle,
    detail,
    failed_reason,
    free_reason,
    start_time,
    max_time,
):
    states = np.asarray(
        states,
        dtype=float,
    )
    alphas = np.asarray(
        alphas,
        dtype=float,
    ).reshape(-1)

    if states.ndim == 1:
        states = states.reshape(1, -1)

    for python_index in range(
        states.shape[0]
    ):
        if _elapsed(start_time) >= max_time:
            detail.reason = (
                "edge_check_time_budget_exceeded"
            )
            detail.timedOut = True
            detail.elapsedTime = _elapsed(
                start_time
            )
            return False, detail

        state_valid, state_detail = _check_state(
            states[python_index, :],
            obstacle,
        )
        detail.numberOfCheckedStates += 1

        if not state_valid:
            detail.reason = failed_reason
            detail.failedSamplePythonIndex = int(
                python_index
            )
            detail.failedSampleIndex = int(
                python_index + 1
            )
            detail.failedAlpha = float(
                alphas[python_index]
            )
            detail.failedConfiguration = (
                states[python_index, :].copy()
            )
            detail.stateDetail = state_detail
            detail.elapsedTime = _elapsed(
                start_time
            )
            return False, detail

    detail.reason = free_reason
    detail.elapsedTime = _elapsed(start_time)
    return True, detail


def rrt_obstacle_free(
    q_from,
    q_to,
    obstacle,
    start_already_valid=False,
    max_time=float("inf"),
):
    """
    离散验证两个关节状态之间的完整边。

    返回：
        is_free, detail
    """
    if not isinstance(
        start_already_valid,
        (bool, np.bool_),
    ):
        raise ValueError(
            "start_already_valid must be a bool."
        )

    max_time = _validate_max_time(
        max_time
    )
    start_time = time.time()
    _increment_statistic(
        obstacle,
        "edgeChecks",
    )

    detail = _empty_edge_detail(
        start_already_valid
    )

    q_from = np.asarray(
        q_from,
        dtype=float,
    ).reshape(-1)
    q_to = np.asarray(
        q_to,
        dtype=float,
    ).reshape(-1)

    detail.qFrom = q_from.copy()
    detail.qTo = q_to.copy()

    if (
        q_from.size != int(obstacle.nq)
        or q_to.size != int(obstacle.nq)
    ):
        detail.reason = (
            "configuration_dimension_mismatch"
        )
        detail.elapsedTime = _elapsed(
            start_time
        )
        return False, detail

    if (
        not np.all(np.isfinite(q_from))
        or not np.all(np.isfinite(q_to))
    ):
        detail.reason = (
            "configuration_contains_nan_or_inf"
        )
        detail.elapsedTime = _elapsed(
            start_time
        )
        return False, detail

    validation_step = float(
        obstacle.validationStep
    )
    zero_edge_tolerance = float(
        obstacle.zeroEdgeTolerance
    )
    max_edge_samples = int(
        obstacle.maxEdgeSamples
    )

    if (
        not np.isfinite(validation_step)
        or validation_step <= 0.0
    ):
        raise ValueError(
            "obstacle.validationStep must be finite and positive."
        )

    if (
        not np.isfinite(zero_edge_tolerance)
        or zero_edge_tolerance < 0.0
    ):
        raise ValueError(
            "obstacle.zeroEdgeTolerance must be finite and non-negative."
        )

    if max_edge_samples < 1:
        raise ValueError(
            "obstacle.maxEdgeSamples must be a positive integer."
        )

    weight = np.asarray(
        obstacle.Weight,
        dtype=float,
    ).reshape(-1)

    if (
        weight.size != int(obstacle.nq)
        or not np.all(np.isfinite(weight))
        or np.any(weight <= 0.0)
    ):
        raise ValueError(
            "obstacle.Weight must contain nq finite positive values."
        )

    raw_max_joint_step = np.asarray(
        obstacle.maxJointStep,
        dtype=float,
    ).reshape(-1)

    if raw_max_joint_step.size == 1:
        max_joint_step = np.repeat(
            raw_max_joint_step,
            int(obstacle.nq),
        )
    else:
        max_joint_step = raw_max_joint_step

    if (
        max_joint_step.size != int(obstacle.nq)
        or not np.all(
            np.isfinite(max_joint_step)
        )
        or np.any(max_joint_step <= 0.0)
    ):
        raise ValueError(
            "obstacle.maxJointStep must be a positive scalar "
            "or nq finite positive values."
        )

    difference = q_to - q_from
    maximum_joint_difference = float(
        np.max(np.abs(difference))
    )
    detail.maximumJointDifference = (
        maximum_joint_difference
    )

    # 零长度或数值上近零的边。
    if (
        maximum_joint_difference
        <= zero_edge_tolerance
    ):
        if maximum_joint_difference == 0.0:
            if start_already_valid:
                detail.reason = (
                    "free_zero_length_edge"
                )
                detail.numberOfSegments = 0
                detail.elapsedTime = _elapsed(
                    start_time
                )
                return True, detail

            states_to_check = q_from.reshape(
                1,
                -1,
            )
            alpha_to_check = np.asarray(
                [0.0],
                dtype=float,
            )
            detail.numberOfSegments = 0

        else:
            if start_already_valid:
                states_to_check = q_to.reshape(
                    1,
                    -1,
                )
                alpha_to_check = np.asarray(
                    [1.0],
                    dtype=float,
                )
            else:
                states_to_check = np.vstack(
                    [q_from, q_to]
                )
                alpha_to_check = np.asarray(
                    [0.0, 1.0],
                    dtype=float,
                )

            detail.numberOfSegments = 1

        if (
            states_to_check.shape[0]
            > max_edge_samples
        ):
            detail.reason = "too_many_edge_samples"
            detail.elapsedTime = _elapsed(
                start_time
            )
            return False, detail

        return _check_state_list(
            states_to_check,
            alpha_to_check,
            obstacle,
            detail,
            "invalid_zero_length_edge",
            "free_zero_length_edge",
            start_time,
            max_time,
        )

    weighted_distance_value = weighted_distance(
        q_from,
        q_to,
        weight,
    )
    number_by_weighted_distance = int(
        math.ceil(
            weighted_distance_value
            / validation_step
        )
    )
    number_by_joint_step = int(
        np.max(
            np.ceil(
                np.abs(difference)
                / max_joint_step
            )
        )
    )
    number_of_segments = max(
        1,
        number_by_weighted_distance,
        number_by_joint_step,
    )

    detail.weightedDistance = (
        weighted_distance_value
    )
    detail.numberByWeightedDistance = (
        number_by_weighted_distance
    )
    detail.numberByJointStep = (
        number_by_joint_step
    )
    detail.numberOfSegments = (
        number_of_segments
    )

    # 完整边的总采样点数，不因跳过起点而放宽。
    if number_of_segments + 1 > max_edge_samples:
        detail.reason = "too_many_edge_samples"
        detail.elapsedTime = _elapsed(
            start_time
        )
        return False, detail

    first_sample = (
        1 if start_already_valid else 0
    )

    for sample_index in range(
        first_sample,
        number_of_segments + 1,
    ):
        if _elapsed(start_time) >= max_time:
            detail.reason = (
                "edge_check_time_budget_exceeded"
            )
            detail.timedOut = True
            detail.elapsedTime = _elapsed(
                start_time
            )
            return False, detail

        alpha = (
            float(sample_index)
            / float(number_of_segments)
        )
        q_check = (
            q_from
            + alpha * difference
        )

        state_valid, state_detail = _check_state(
            q_check,
            obstacle,
        )
        detail.numberOfCheckedStates += 1

        if not state_valid:
            detail.reason = (
                "edge_not_collision_free"
            )
            detail.failedSamplePythonIndex = int(
                sample_index
            )
            detail.failedSampleIndex = int(
                sample_index + 1
            )
            detail.failedAlpha = float(alpha)
            detail.failedConfiguration = (
                q_check.copy()
            )
            detail.stateDetail = state_detail
            detail.elapsedTime = _elapsed(
                start_time
            )
            return False, detail

    detail.reason = "free"
    detail.elapsedTime = _elapsed(start_time)
    return True, detail


def _empty_path_report(path):
    report = ConfigNode()
    report.reason = ""
    report.numberOfNodes = int(
        path.shape[0]
    )
    report.numberOfEdges = max(
        0,
        int(path.shape[0]) - 1,
    )
    report.checkedEdges = 0
    report.numberOfCheckedStates = 0

    # MATLAB 1-based 边编号。
    report.failedEdgeIndex = float("nan")

    # Python 0-based 边编号。
    report.failedEdgePythonIndex = float("nan")

    report.edgeDetail = None
    report.firstStateDetail = None
    report.timedOut = False
    report.elapsedTime = 0.0
    return report


def rrt_validate_path(
    path,
    obstacle,
    max_time=float("inf"),
):
    """
    验证完整 N x nq 路径。

    首点单独检查；随后每条边使用 start_already_valid=true，避免相邻边
    重复检查共享端点。
    """
    max_time = _validate_max_time(
        max_time
    )
    start_time = time.time()

    raw_path = np.asarray(
        path,
        dtype=float,
    )

    if raw_path.size == 0:
        normalised_path = np.zeros(
            (0, int(obstacle.nq)),
            dtype=float,
        )
    elif raw_path.ndim == 1:
        normalised_path = raw_path.reshape(
            1,
            -1,
        )
    elif raw_path.ndim == 2:
        normalised_path = raw_path
    else:
        normalised_path = raw_path.reshape(
            raw_path.shape[0],
            -1,
        )

    report = _empty_path_report(
        normalised_path
    )

    if normalised_path.shape[0] == 0:
        report.reason = "empty_path"
        report.elapsedTime = _elapsed(
            start_time
        )
        return False, report

    if (
        normalised_path.shape[1]
        != int(obstacle.nq)
    ):
        report.reason = "path_dimension_mismatch"
        report.elapsedTime = _elapsed(
            start_time
        )
        return False, report

    if not np.all(
        np.isfinite(normalised_path)
    ):
        report.reason = (
            "path_contains_nan_or_inf"
        )
        report.elapsedTime = _elapsed(
            start_time
        )
        return False, report

    first_valid, first_detail = _check_state(
        normalised_path[0, :],
        obstacle,
    )
    report.numberOfCheckedStates = 1
    report.firstStateDetail = first_detail

    if not first_valid:
        report.reason = (
            "invalid_first_path_state"
        )
        report.edgeDetail = first_detail
        report.elapsedTime = _elapsed(
            start_time
        )
        return False, report

    if normalised_path.shape[0] == 1:
        report.reason = (
            "valid_single_node_path"
        )
        report.elapsedTime = _elapsed(
            start_time
        )
        return True, report

    for edge_index in range(
        normalised_path.shape[0] - 1
    ):
        remaining_time = (
            max_time
            - _elapsed(start_time)
        )

        if remaining_time <= 0.0:
            report.reason = (
                "path_validation_time_budget_exceeded"
            )
            report.timedOut = True
            report.elapsedTime = _elapsed(
                start_time
            )
            return False, report

        edge_valid, edge_detail = (
            rrt_obstacle_free(
                normalised_path[edge_index, :],
                normalised_path[
                    edge_index + 1,
                    :
                ],
                obstacle,
                True,
                remaining_time,
            )
        )

        report.checkedEdges = int(
            edge_index + 1
        )
        report.numberOfCheckedStates += int(
            edge_detail.numberOfCheckedStates
        )

        if not edge_valid:
            if bool(
                getattr(
                    edge_detail,
                    "timedOut",
                    False,
                )
            ):
                report.reason = (
                    "path_validation_time_budget_exceeded"
                )
                report.timedOut = True
            else:
                report.reason = (
                    "invalid_path_edge"
                )

            report.failedEdgePythonIndex = int(
                edge_index
            )
            report.failedEdgeIndex = int(
                edge_index + 1
            )
            report.edgeDetail = edge_detail
            report.elapsedTime = _elapsed(
                start_time
            )
            return False, report

    report.reason = "valid"
    report.elapsedTime = _elapsed(start_time)
    return True, report


# MATLAB 名称兼容别名。
RRT_ObstacleFree = rrt_obstacle_free
RRT_ValidatePath = rrt_validate_path
