# -*- coding: utf-8 -*-
"""
RRT 路径 Shortcut 后处理。

主要对应 MATLAB：
    RRT_ShortcutPath.m

实现 v18“单证书链”语义：

A. 使用较粗分辨率，从当前节点向尽可能远的后续节点提出最大跨度长弦。

B. 只用严格 obstacle 认证新生成的长弦。

C. 未被删除的原始相邻 RRT 边不在 Shortcut 阶段重复认证。

D. 粗检误判时，恢复该区间中点并继续尝试更短长弦。

E. 严格检查超时时，恢复当前及后续全部原始节点；不把预算不足误报为
   路径碰撞失败。

F. 最终完整认证仍交给后续全局三次 B 样条和控制周期重采样路径。
"""

from __future__ import absolute_import, division, print_function

import copy
import time

import numpy as np

from .config_node import ConfigNode
from .metric import (
    path_length,
    weighted_distance,
)
from .path_validation import (
    rrt_obstacle_free,
)


def _elapsed(start_time):
    return float(time.time() - start_time)


def _report_field(data, name, default_value):
    if data is None:
        return default_value

    if isinstance(data, dict):
        value = data.get(name, default_value)
    else:
        value = getattr(
            data,
            name,
            default_value,
        )

    if value is None:
        return default_value

    return value


def _initialize_report(path):
    report = ConfigNode()
    report.attempts = 0
    report.systematicAttempts = 0
    report.systematicAccepted = 0
    report.randomAttempts = 0
    report.randomAccepted = 0
    report.accepted = 0
    report.systematicComplete = False
    report.edgeTimeouts = 0
    report.lazySplits = 0
    report.restoredNodes = 0
    report.rawNodeCount = int(path.shape[0])
    report.shortNodeCount = int(path.shape[0])
    report.rawLength = 0.0
    report.shortLength = 0.0
    report.lengthReductionRatio = 0.0
    report.nodeReductionRatio = 0.0
    report.coarseElapsedTime = 0.0
    report.strictElapsedTime = 0.0
    report.elapsedTime = 0.0
    report.coarseSelectedNodeCount = int(
        path.shape[0]
    )
    report.coarseCheckedStates = 0
    report.strictCheckedShortcutEdges = 0
    report.strictCertifiedShortcutEdgeCount = 0
    report.strictCertifiedEdgeCount = 0
    report.strictCheckedStates = 0
    report.totalEdgeCount = max(
        0,
        int(path.shape[0]) - 1,
    )
    report.deferredRawEdgeCount = (
        report.totalEdgeCount
    )
    report.finalCertificationDeferred = True
    report.budgetExhausted = False
    report.valid = False
    report.completed = False
    report.timedOut = False
    report.inputPathAlreadyValid = False
    report.lastEdgeDetail = None

    report.validation = ConfigNode.from_mapping(
        {
            "reason": "not_run",
            "timedOut": False,
            "elapsedTime": 0.0,
            "checkedEdges": 0,
            "numberOfEdges": report.totalEdgeCount,
            "numberOfCheckedStates": 0,
            "failedEdgeIndex": float("nan"),
            "edgeDetail": None,
        }
    )
    return report


def _restore_all_remaining_raw_nodes(
    indices,
    edge_index,
    number_of_raw_nodes,
):
    first_raw = int(indices[edge_index])

    prefix = list(
        indices[:edge_index + 1]
    )
    tail = list(
        range(
            first_raw + 1,
            int(number_of_raw_nodes),
        )
    )

    output = []
    seen = set()

    for index in prefix + tail:
        index = int(index)
        if index in seen:
            continue
        seen.add(index)
        output.append(index)

    return output


def _coarse_visibility_obstacle(
    coarse_obstacle,
):
    """
    浅拷贝配置字段，但共享 Pinocchio GeometryModel/GeometryData。

    Shortcut 在一个线程内顺序执行，因此共享可变 GeometryData 是安全的。
    并行 worker 仍必须拥有各自独立的 obstacle。
    """
    visibility_obstacle = copy.copy(
        coarse_obstacle
    )

    raw_joint_step = np.asarray(
        coarse_obstacle.maxJointStep,
        dtype=float,
    )
    coarse_joint_step = np.minimum(
        2.0 * raw_joint_step,
        np.deg2rad(6.0),
    )

    if coarse_joint_step.size == 1:
        visibility_obstacle.maxJointStep = float(
            coarse_joint_step.reshape(-1)[0]
        )
    else:
        visibility_obstacle.maxJointStep = (
            coarse_joint_step.copy()
        )

    visibility_obstacle.validationStep = (
        2.0
        * float(
            coarse_obstacle.validationStep
        )
    )

    return visibility_obstacle


def rrt_shortcut_path(
    raw_path,
    obstacle,
    number_of_attempts=160,
    random_seed=1,
    max_time=float("inf"),
    input_path_already_valid=False,
    coarse_obstacle=None,
):
    """
    执行 v18 Rope 风格最大跨度 Shortcut。

    random_seed 为了接口兼容保留。当前 v18 算法没有随机阶段，因此不会
    修改全局 NumPy/Python RNG。
    """
    if (
        not isinstance(
            number_of_attempts,
            (int, np.integer),
        )
        or int(number_of_attempts) < 0
    ):
        raise ValueError(
            "number_of_attempts must be a non-negative integer."
        )

    if (
        not np.isscalar(max_time)
        or np.isnan(float(max_time))
        or float(max_time) <= 0.0
    ):
        raise ValueError(
            "max_time must be positive; +Inf is allowed."
        )

    if not isinstance(
        input_path_already_valid,
        (bool, np.bool_),
    ):
        raise ValueError(
            "input_path_already_valid must be a bool."
        )

    if coarse_obstacle is None:
        coarse_obstacle = obstacle

    raw_path = np.asarray(
        raw_path,
        dtype=float,
    )

    if raw_path.size == 0:
        raw_path = np.zeros(
            (0, int(obstacle.nq)),
            dtype=float,
        )
    elif raw_path.ndim == 1:
        raw_path = raw_path.reshape(
            1,
            -1,
        )

    if raw_path.ndim != 2:
        raise ValueError(
            "raw_path must be N x nq."
        )

    if (
        raw_path.shape[1]
        != int(obstacle.nq)
    ):
        raise ValueError(
            "raw_path columns must equal obstacle.nq."
        )

    if not np.all(np.isfinite(raw_path)):
        raise ValueError(
            "raw_path cannot contain NaN or Inf."
        )

    report = _initialize_report(
        raw_path
    )

    if raw_path.shape[0] == 0:
        report.valid = True
        report.completed = True
        return raw_path.copy(), report

    weight = np.asarray(
        obstacle.Weight,
        dtype=float,
    ).reshape(-1)

    if (
        weight.size != raw_path.shape[1]
        or not np.all(np.isfinite(weight))
        or np.any(weight <= 0.0)
    ):
        raise ValueError(
            "obstacle.Weight must contain nq finite positive values."
        )

    start_time = time.time()
    number_of_raw_nodes = int(
        raw_path.shape[0]
    )
    active_raw_indices = list(
        range(number_of_raw_nodes)
    )

    report.rawLength = path_length(
        raw_path,
        weight,
    )
    report.inputPathAlreadyValid = bool(
        input_path_already_valid
    )

    visibility_obstacle = (
        _coarse_visibility_obstacle(
            coarse_obstacle
        )
    )

    if number_of_raw_nodes <= 2:
        coarse_deadline = 0.0
    else:
        coarse_deadline = min(
            0.45,
            0.30 * float(max_time),
        )

    # A. Rope 风格最大跨度粗筛。
    if (
        coarse_deadline > 0.0
        and int(number_of_attempts) > 0
    ):
        selected = [0]
        current_index = 0

        while (
            current_index
            < number_of_raw_nodes - 1
            and _elapsed(start_time)
            < coarse_deadline
            and report.systematicAttempts
            < int(number_of_attempts)
        ):
            selected_next = (
                current_index + 1
            )

            candidate_indices = range(
                number_of_raw_nodes - 1,
                current_index + 1,
                -1,
            )

            for candidate_index in candidate_indices:
                if (
                    _elapsed(start_time)
                    >= coarse_deadline
                    or report.systematicAttempts
                    >= int(number_of_attempts)
                ):
                    break

                old_length = path_length(
                    raw_path[
                        current_index:
                        candidate_index + 1,
                        :
                    ],
                    weight,
                )
                new_length = weighted_distance(
                    raw_path[current_index, :],
                    raw_path[candidate_index, :],
                    weight,
                )

                if (
                    new_length
                    >= old_length - 1.0e-12
                ):
                    continue

                report.systematicAttempts += 1
                edge_budget = min(
                    0.14,
                    max(
                        0.001,
                        coarse_deadline
                        - _elapsed(start_time),
                    ),
                )

                coarse_free, coarse_detail = (
                    rrt_obstacle_free(
                        raw_path[current_index, :],
                        raw_path[candidate_index, :],
                        visibility_obstacle,
                        True,
                        edge_budget,
                    )
                )

                report.coarseCheckedStates += int(
                    _report_field(
                        coarse_detail,
                        "numberOfCheckedStates",
                        0,
                    )
                )

                if bool(
                    _report_field(
                        coarse_detail,
                        "timedOut",
                        False,
                    )
                ):
                    report.edgeTimeouts += 1
                    continue

                if coarse_free:
                    selected_next = int(
                        candidate_index
                    )
                    report.systematicAccepted += 1
                    break

            selected.append(selected_next)
            current_index = selected_next

        if selected[-1] < number_of_raw_nodes - 1:
            selected.extend(
                list(
                    range(
                        selected[-1] + 1,
                        number_of_raw_nodes,
                    )
                )
            )

        # stable unique
        active_raw_indices = []
        seen = set()
        for index in selected:
            index = int(index)
            if index in seen:
                continue
            seen.add(index)
            active_raw_indices.append(index)

    report.systematicComplete = bool(
        active_raw_indices[-1]
        == number_of_raw_nodes - 1
    )
    report.coarseElapsedTime = _elapsed(
        start_time
    )
    report.coarseSelectedNodeCount = len(
        active_raw_indices
    )

    # B. 只认证新增长弦；失败或超时恢复原始节点。
    edge_index = 0
    strict_start_time = time.time()

    while edge_index < len(
        active_raw_indices
    ) - 1:
        raw_from = int(
            active_raw_indices[edge_index]
        )
        raw_to = int(
            active_raw_indices[edge_index + 1]
        )

        if raw_to == raw_from + 1:
            edge_index += 1
            continue

        remaining_time = (
            float(max_time)
            - _elapsed(start_time)
        )

        if remaining_time <= 0.01:
            active_raw_indices = (
                _restore_all_remaining_raw_nodes(
                    active_raw_indices,
                    edge_index,
                    number_of_raw_nodes,
                )
            )
            report.budgetExhausted = True
            break

        edge_free, edge_detail = (
            rrt_obstacle_free(
                raw_path[raw_from, :],
                raw_path[raw_to, :],
                obstacle,
                True,
                remaining_time,
            )
        )

        report.strictCheckedShortcutEdges += 1
        report.strictCheckedStates += int(
            _report_field(
                edge_detail,
                "numberOfCheckedStates",
                0,
            )
        )
        report.lastEdgeDetail = edge_detail

        edge_timed_out = bool(
            _report_field(
                edge_detail,
                "timedOut",
                False,
            )
        )

        if edge_free and not edge_timed_out:
            report.strictCertifiedShortcutEdgeCount += 1
            edge_index += 1
            continue

        if edge_timed_out:
            active_raw_indices = (
                _restore_all_remaining_raw_nodes(
                    active_raw_indices,
                    edge_index,
                    number_of_raw_nodes,
                )
            )
            report.edgeTimeouts += 1
            report.budgetExhausted = True
            break

        # 粗检误判：恢复区间中点。
        split_raw = int(
            (raw_from + raw_to) // 2
        )

        if (
            split_raw <= raw_from
            or split_raw >= raw_to
        ):
            # 数值保险：恢复全部内部原始节点。
            replacement = list(
                range(
                    raw_from + 1,
                    raw_to,
                )
            )
        else:
            replacement = [split_raw]

        active_raw_indices = (
            active_raw_indices[:edge_index + 1]
            + replacement
            + active_raw_indices[edge_index + 1:]
        )

        # stable unique，防止重复中点导致死循环。
        unique_indices = []
        seen = set()
        for index in active_raw_indices:
            index = int(index)
            if index in seen:
                continue
            seen.add(index)
            unique_indices.append(index)
        active_raw_indices = unique_indices

        report.lazySplits += 1
        report.restoredNodes += len(
            replacement
        )

    short_path = raw_path[
        np.asarray(
            active_raw_indices,
            dtype=int,
        ),
        :
    ].copy()

    report.strictElapsedTime = _elapsed(
        strict_start_time
    )
    report.attempts = (
        report.systematicAttempts
    )
    report.accepted = max(
        0,
        number_of_raw_nodes
        - short_path.shape[0],
    )
    report.randomAttempts = 0
    report.randomAccepted = 0
    report.shortNodeCount = int(
        short_path.shape[0]
    )
    report.shortLength = path_length(
        short_path,
        weight,
    )

    denominator_length = max(
        report.rawLength,
        np.finfo(float).eps,
    )
    report.lengthReductionRatio = max(
        0.0,
        1.0
        - report.shortLength
        / denominator_length,
    )
    report.nodeReductionRatio = max(
        0.0,
        1.0
        - float(report.shortNodeCount)
        / float(
            max(report.rawNodeCount, 1)
        ),
    )
    report.totalEdgeCount = max(
        0,
        report.shortNodeCount - 1,
    )
    report.strictCertifiedEdgeCount = (
        report.strictCertifiedShortcutEdgeCount
    )
    report.deferredRawEdgeCount = (
        report.totalEdgeCount
        - report.strictCertifiedShortcutEdgeCount
    )
    report.finalCertificationDeferred = True
    report.valid = True
    report.completed = True
    report.timedOut = False
    report.elapsedTime = _elapsed(
        start_time
    )

    report.validation = ConfigNode.from_mapping(
        {
            "reason":
                "final_certification_deferred_to_cubic_bspline",
            "timedOut": False,
            "elapsedTime":
                report.strictElapsedTime,
            "checkedEdges":
                report.strictCheckedShortcutEdges,
            "numberOfEdges":
                report.totalEdgeCount,
            "numberOfCheckedStates":
                report.strictCheckedStates,
            "failedEdgeIndex":
                float("nan"),
            "edgeDetail":
                report.lastEdgeDetail,
        }
    )

    return short_path, report


def shortcut_path(
    path,
    edge_validator,
    random_generator,
    iterations,
):
    """
    旧 starter RRTConnectPlanner 的兼容接口。

    该函数保留早期随机删点行为，只为尚未转换的主规划器不立即失效。
    正式路径后处理必须调用 rrt_shortcut_path。
    """
    result = [
        np.asarray(
            state,
            dtype=float,
        ).reshape(-1).copy()
        for state in path
    ]

    if len(result) < 3:
        return result

    for _ in range(int(iterations)):
        if len(result) < 3:
            break

        first = random_generator.randint(
            0,
            len(result) - 3,
        )
        second = random_generator.randint(
            first + 2,
            len(result) - 1,
        )

        if edge_validator.is_edge_valid(
            result[first],
            result[second],
        ):
            result = (
                result[:first + 1]
                + result[second:]
            )

    return result


# MATLAB 名称兼容别名。
RRT_ShortcutPath = rrt_shortcut_path
