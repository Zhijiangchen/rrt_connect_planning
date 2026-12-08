#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
世界 TCP 目标到均匀关节控制轨迹的在线总入口。

对应 MATLAB：
    plan_world_target_rrt.m

完整目标链路：

    世界 TCP 目标
        -> 多初值 IK
        -> 多目标 RRT-Connect
        -> Shortcut
        -> 严格认证 C2 三次 B 样条
        -> TOPP-RA
        -> 固定周期重采样

当前转换状态：

    已完成：
        起点检查、工作空间依赖接口、IK、多目标候选筛选、基座分支排序、
        时间预算、自动引导点、结果结构、下游轨迹规划调用合同。

    当前主链依赖已经转换。未来可选算法若缺失时，本函数仍返回：
    success = False
    reason  = "missing_dependency:<name>"

不会把未经完整认证的简单插值轨迹伪装成成功结果。
"""

from __future__ import absolute_import, division, print_function

import math
import time

import numpy as np

from .config_node import ConfigNode
from .metric import weighted_distance
from .planner_dependencies import (
    MissingPlannerDependency,
    resolve_callable,
)


def _elapsed(start_time):
    return float(time.time() - start_time)


def _as_node(options):
    if options is None:
        return ConfigNode()

    if isinstance(options, ConfigNode):
        return options.copy()

    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)

    raise TypeError(
        "options must be a dict or ConfigNode."
    )


def _get_field(data, name, default_value=None):
    if data is None:
        return default_value

    if isinstance(data, dict):
        return data.get(name, default_value)

    return getattr(data, name, default_value)


def _set_field(data, name, value):
    if isinstance(data, dict):
        data[name] = value
    else:
        setattr(data, name, value)


def _stable_unique_rows(matrix, decimals=12):
    matrix = np.asarray(matrix, dtype=float)

    if matrix.size == 0:
        if matrix.ndim == 2:
            return matrix.copy()
        return np.zeros((0, 0), dtype=float)

    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)

    rounded = np.round(matrix, decimals)
    output = []
    seen = set()

    for index in range(rounded.shape[0]):
        key = tuple(rounded[index, :].tolist())
        if key in seen:
            continue
        seen.add(key)
        output.append(matrix[index, :].copy())

    return np.vstack(output)


def empty_trajectory(cfg):
    trajectory = ConfigNode()
    trajectory.time = np.zeros(0, dtype=float)
    trajectory.position = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    trajectory.velocity = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    trajectory.acceleration = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    trajectory.q = trajectory.position.copy()
    trajectory.dq = trajectory.velocity.copy()
    trajectory.ddq = (
        trajectory.acceleration.copy()
    )
    trajectory.sampleTime = float("nan")

    if hasattr(cfg, "jointNames"):
        trajectory.jointNames = [
            str(name)
            for name in cfg.jointNames
        ]
    else:
        trajectory.jointNames = [
            "joint_{}".format(index + 1)
            for index in range(int(cfg.nq))
        ]

    return trajectory


def initialize_result(
    cfg,
    q_start,
    target_world_tcp,
    options,
):
    result = ConfigNode()
    result.success = False
    result.reason = ""
    result.qStart = np.asarray(
        q_start,
        dtype=float,
    ).reshape(-1).copy()
    result.qGoal = np.zeros(0, dtype=float)
    result.goalCandidates = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )

    # MATLAB 兼容：1-based；Python 字段：0-based。
    result.selectedGoalCandidateIndex = float("nan")
    result.selectedGoalCandidatePythonIndex = (
        float("nan")
    )

    result.directConnectionReports = []
    result.trajectoryAttempts = []
    result.TWorldTCPGoal = np.asarray(
        target_world_tcp,
        dtype=float,
    ).reshape(4, 4).copy()
    result.ik = None
    result.workspace = None
    result.startDetail = None
    result.fastCollisionReport = None
    result.rrtInfo = None
    result.rawPath = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.shortPath = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.finalPath = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.shortcutReport = None
    result.smoothingReport = None
    result.timeReport = None
    result.resampleReport = None
    result.trajectoryReport = None
    result.trajectory = empty_trajectory(cfg)
    result.time = np.zeros(0, dtype=float)
    result.q = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.dq = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.ddq = np.zeros(
        (0, int(cfg.nq)),
        dtype=float,
    )
    result.simulinkInput = None
    result.goalFK = None
    result.computationTime = float("nan")
    result.withinComputationTimeTarget = False
    result.options = options
    result.stageTime = ConfigNode.from_mapping(
        {
            "ik": float("nan"),
            "trajectoryPlanning": float("nan"),
        }
    )
    return result


def degree_to_method(degree):
    degree = int(degree)

    if degree == 0:
        return "none"
    if degree == 3:
        return "cubic"
    if degree == 5:
        return "quintic"

    raise ValueError(
        "Unsupported B-spline degree: {}.".format(
            degree
        )
    )


def apply_world_target_defaults(options, cfg):
    """
    对应 MATLAB applyDefaults(options,cfg)。

    所有算法默认值只来自 cfg；options 只覆盖单次调用。
    """
    options = _as_node(options)

    defaults = ConfigNode.from_mapping(
        {
            "maxComputationTime":
                cfg.planning.totalTime,
            "ikTimeBudget":
                cfg.planning.ikTime,
            "minimumTrajectoryPlanningBudget":
                cfg.planning.minimumTrajectoryPlanningBudget,
            "rrtTimeBudget":
                cfg.planning.rrtTime,
            "postprocessReserve":
                cfg.planning.postProcessTime,
            "quickProbeTimePerGoal":
                cfg.planning.quickProbeTimePerGoal,
            "retryBestGoalWithRemainingTime":
                cfg.planning.retryBestGoalWithRemainingTime,
            "useMultiGoalForest":
                cfg.rrt.useMultiGoalForest,
            "useCombinedFastSearchCollision":
                cfg.rrt.useCombinedFastSearchCollision,

            "maxIterations":
                cfg.rrt.maxIterations,
            "randomSeed":
                cfg.rrt.randomSeed,
            "maxGoalCandidates":
                cfg.rrt.maxGoalCandidates,
            "searchResolutionScale":
                cfg.rrt.searchResolutionScale,
            "maximumSearchJointStep":
                cfg.rrt.maximumSearchJointStep,
            "searchStepSize":
                cfg.rrt.extendStep,
            "adaptivePartialExtension":
                cfg.rrt.adaptivePartialExtension,
            "minimumPartialProgress":
                cfg.rrt.minimumPartialProgress,
            "guideConfigurations":
                cfg.rrt.guideConfigurations,
            "startRetractionOffsets":
                cfg.rrt.startRetractionOffsets,
            "guideSampleRate":
                cfg.rrt.guideSampleRate,
            "oppositeTreeSampleRate":
                cfg.rrt.oppositeTreeSampleRate,
            "repairSampleRate":
                cfg.rrt.repairSampleRate,
            "informedSampleRate":
                cfg.rrt.informedSampleRate,
            "informedCorridorRadius":
                cfg.rrt.informedCorridorRadius,
            "localTreeSampleRate":
                cfg.rrt.localTreeSampleRate,
            "localTreeSampleRadius":
                cfg.rrt.localTreeSampleRadius,
            "maximumGoalBias":
                cfg.rrt.maximumGoalBias,
            "repairRadius":
                cfg.rrt.repairRadius,
            "repairQueueLimit":
                cfg.rrt.repairQueueLimit,
            "repairsPerFailure":
                cfg.rrt.repairsPerFailure,
            "useLowDiscrepancySampling":
                cfg.rrt.useLowDiscrepancySampling,
            "adaptiveStepReduction":
                cfg.rrt.adaptiveStepReduction,
            "minimumAdaptiveStep":
                cfg.rrt.minimumAdaptiveStep,
            "failurePenaltyDistance":
                cfg.rrt.failurePenaltyDistance,
            "maximumFailurePenaltyCount":
                cfg.rrt.maximumFailurePenaltyCount,
            "duplicateNodeTolerance":
                cfg.rrt.duplicateNodeTolerance,

            "tryDirectConnection":
                cfg.ik.tryDirectConnection,
            "directConnectionTimePerGoal":
                cfg.ik.directConnectionTimePerGoal,

            "shortcutAttempts":
                cfg.postprocess.shortcutAttempts,
            "shortcutTimeBudget":
                cfg.postprocess.shortcutTime,
            "rawValidationTimeBudget":
                cfg.postprocess.rawValidationTime,
            "minimumTailTime":
                cfg.postprocess.minimumTailTime,
            "minimumShortcutTime":
                cfg.postprocess.minimumShortcutTime,
            "minimumSmoothingTime":
                cfg.postprocess.minimumSmoothingTime,
            "smoothDegree":
                cfg.postprocess.smoothDegree,
            "smoothSampleCount":
                cfg.postprocess.smoothingSampleCount,
            "controlPointStep":
                cfg.postprocess.controlPointStep,
            "smoothingRefinementFactors":
                cfg.postprocess.smoothingRefinementFactors,
            "smoothingValidationTimeBudget":
                cfg.postprocess.smoothingValidationTime,
            "fallbackToShortcut":
                cfg.postprocess.fallbackToShortcut,
            "requireC2Cubic":
                cfg.postprocess.requireC2Cubic,
            "maximumSmoothedLengthRatio":
                cfg.postprocess.maximumSmoothedLengthRatio,
            "nonlocalRepeatTolerance":
                cfg.postprocess.nonlocalRepeatTolerance,

            "desiredTrajectoryTime":
                cfg.trajectory.desiredTime,
            "maximumExecutionTime":
                cfg.trajectory.maximumExecutionTime,
            "enforceMaximumExecutionTime":
                cfg.trajectory.enforceMaximumExecutionTime,
            "preferTOPPRA":
                cfg.trajectory.preferTOPPRA,
            "sampleTime":
                cfg.trajectory.sampleTime,
            "autoScaleIfInfeasible":
                cfg.trajectory.autoScaleIfInfeasible,
            "timeScaleSafetyFactor":
                cfg.trajectory.timeScaleSafetyFactor,
            "limitSafetyFactor":
                cfg.trajectory.limitSafetyFactor,
            "solverSamples":
                cfg.trajectory.solverSamples,
            "checkToppCollision":
                cfg.trajectory.checkToppCollision,
            "checkFinalControlCollision":
                cfg.trajectory.checkFinalControlCollision,
            "finalCollisionTimeBudget":
                cfg.postprocess.finalCollisionTime,

            "enableFixedBaseCollisionFastPath":
                cfg.runtime.enableFixedBaseCollisionFastPath,
            "storeTrees":
                cfg.runtime.storeTrees,
            "returnSimulinkInput":
                cfg.runtime.returnSimulinkInput,
            "printSummary":
                cfg.runtime.printSummary,
        }
    )

    for name, value in defaults.items():
        if (
            not hasattr(options, name)
            or getattr(options, name) is None
        ):
            setattr(options, name, value)

    if (
        not hasattr(options, "ik")
        or options.ik is None
    ):
        options.ik = ConfigNode()

    if not isinstance(options.ik, ConfigNode):
        options.ik = ConfigNode.from_mapping(
            options.ik
        )

    ik_defaults = cfg.ik.copy()
    ik_defaults.maxSolveTime = (
        options.ikTimeBudget
    )

    for name, value in ik_defaults.items():
        if (
            not hasattr(options.ik, name)
            or getattr(options.ik, name) is None
        ):
            setattr(options.ik, name, value)

    positive_fields = [
        "maxComputationTime",
        "ikTimeBudget",
        "rrtTimeBudget",
        "desiredTrajectoryTime",
        "maximumExecutionTime",
        "sampleTime",
        "quickProbeTimePerGoal",
        "directConnectionTimePerGoal",
    ]

    for name in positive_fields:
        value = float(getattr(options, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                "options.{} must be finite and positive.".format(
                    name
                )
            )

    if (
        not np.isfinite(
            float(options.postprocessReserve)
        )
        or float(options.postprocessReserve) < 0.0
    ):
        raise ValueError(
            "options.postprocessReserve must be finite "
            "and non-negative."
        )

    if int(options.maxGoalCandidates) < 1:
        raise ValueError(
            "options.maxGoalCandidates must be >= 1."
        )

    logical_names = [
        "adaptivePartialExtension",
        "tryDirectConnection",
        "retryBestGoalWithRemainingTime",
        "useMultiGoalForest",
        "useCombinedFastSearchCollision",
        "requireC2Cubic",
        "enforceMaximumExecutionTime",
        "preferTOPPRA",
    ]

    for name in logical_names:
        if not isinstance(
            getattr(options, name),
            (bool, np.bool_),
        ):
            raise ValueError(
                "options.{} must be bool.".format(name)
            )

    if (
        float(options.desiredTrajectoryTime)
        > float(options.maximumExecutionTime)
        + np.finfo(float).eps
    ):
        raise ValueError(
            "desiredTrajectoryTime cannot exceed "
            "maximumExecutionTime."
        )

    guide_configurations = np.asarray(
        options.guideConfigurations,
        dtype=float,
    )

    if guide_configurations.size == 0:
        guide_configurations = np.zeros(
            (0, int(cfg.nq)),
            dtype=float,
        )
    elif guide_configurations.ndim == 1:
        guide_configurations = (
            guide_configurations.reshape(1, -1)
        )

    if (
        guide_configurations.ndim != 2
        or guide_configurations.shape[1]
        != int(cfg.nq)
        or not np.all(
            np.isfinite(guide_configurations)
        )
    ):
        raise ValueError(
            "guideConfigurations must be finite M x nq."
        )

    options.guideConfigurations = (
        guide_configurations
    )

    if (
        float(options.ikTimeBudget)
        >= float(options.maxComputationTime)
    ):
        raise ValueError(
            "ikTimeBudget must be less than "
            "maxComputationTime."
        )

    if int(options.smoothDegree) not in (
        0,
        3,
        5,
    ):
        raise ValueError(
            "smoothDegree must be 0, 3 or 5."
        )

    return options


def select_diverse_goal_portfolio(
    candidates,
    q_start,
    weight,
    max_count,
):
    """
    保留第一名，然后用最远点策略补充不同关节分支。
    """
    candidates = np.asarray(
        candidates,
        dtype=float,
    )
    if candidates.ndim == 1:
        candidates = candidates.reshape(1, -1)

    q_start = np.asarray(
        q_start,
        dtype=float,
    ).reshape(-1)
    weight = np.asarray(
        weight,
        dtype=float,
    ).reshape(-1)

    number_of_candidates = int(
        candidates.shape[0]
    )

    if number_of_candidates <= int(max_count):
        return (
            candidates.copy(),
            np.arange(
                number_of_candidates,
                dtype=int,
            ),
        )

    selected_indices = [0]
    remaining = list(
        range(1, number_of_candidates)
    )

    while (
        len(selected_indices) < int(max_count)
        and remaining
    ):
        scores = []

        for candidate_index in remaining:
            diversity = min(
                weighted_distance(
                    candidates[selected_index, :],
                    candidates[candidate_index, :],
                    weight,
                )
                for selected_index in selected_indices
            )
            start_cost = weighted_distance(
                q_start,
                candidates[candidate_index, :],
                weight,
            )
            scores.append(
                diversity - 0.15 * start_cost
            )

        best_local = int(np.argmax(scores))
        selected_indices.append(
            remaining[best_local]
        )
        del remaining[best_local]

    selected_indices_array = np.asarray(
        selected_indices,
        dtype=int,
    )

    return (
        candidates[selected_indices_array, :].copy(),
        selected_indices_array,
    )


def joint_motion_time_lower_bound(
    q_start,
    q_goal,
    cfg,
):
    """
    同步静止到静止的乐观速度/加速度下界，只用于目标根排序。
    """
    distance = np.abs(
        np.asarray(
            q_goal,
            dtype=float,
        ).reshape(-1)
        - np.asarray(
            q_start,
            dtype=float,
        ).reshape(-1)
    )
    velocity = np.asarray(
        cfg.qdPlanMax,
        dtype=float,
    ).reshape(-1)
    acceleration = np.asarray(
        cfg.qddSoftMax,
        dtype=float,
    ).reshape(-1)

    switch_distance = (
        velocity * velocity / acceleration
    )
    triangular = distance <= switch_distance
    joint_time = np.zeros_like(distance)

    joint_time[triangular] = (
        2.0
        * np.sqrt(
            distance[triangular]
            / acceleration[triangular]
        )
    )
    joint_time[
        np.logical_not(triangular)
    ] = (
        distance[
            np.logical_not(triangular)
        ]
        / velocity[
            np.logical_not(triangular)
        ]
        + velocity[
            np.logical_not(triangular)
        ]
        / acceleration[
            np.logical_not(triangular)
        ]
    )

    return float(np.max(joint_time))


def prioritize_base_branches(
    candidates,
    q_start,
    cfg,
):
    """
    近基座分支优先，但不删除唯一可行的远分支。
    """
    candidates = np.asarray(
        candidates,
        dtype=float,
    )

    if candidates.size == 0:
        return (
            np.zeros(
                (0, int(cfg.nq)),
                dtype=float,
            ),
            np.zeros(0, dtype=int),
        )

    if candidates.ndim == 1:
        candidates = candidates.reshape(1, -1)

    q_start = np.asarray(
        q_start,
        dtype=float,
    ).reshape(-1)
    base_delta = np.abs(
        candidates[:, 0] - q_start[0]
    )
    is_far = (
        base_delta
        > float(
            cfg.ik.preferredBaseBranchChange
        )
    )
    joint_range = (
        np.asarray(cfg.qPlanMax, dtype=float)
        - np.asarray(cfg.qPlanMin, dtype=float)
    )
    normalized_distance = np.linalg.norm(
        (
            candidates
            - q_start.reshape(1, -1)
        )
        / joint_range.reshape(1, -1),
        axis=1,
    )
    minimum_execution_time = np.asarray(
        [
            joint_motion_time_lower_bound(
                q_start,
                candidates[index, :],
                cfg,
            )
            for index in range(
                candidates.shape[0]
            )
        ],
        dtype=float,
    )

    # np.lexsort 的最后一个 key 是主排序键。
    order = np.lexsort(
        (
            base_delta,
            normalized_distance,
            minimum_execution_time,
            is_far.astype(int),
        )
    )

    return (
        candidates[order, :].copy(),
        order.astype(int),
    )


def build_automatic_guide_configurations(
    q_start,
    goal_candidates,
    cfg,
):
    """
    为大基座旋转和高位目标生成确定性缩臂/抬肘引导样本。
    """
    q_start = np.asarray(
        q_start,
        dtype=float,
    ).reshape(-1)
    goal_candidates = np.asarray(
        goal_candidates,
        dtype=float,
    )

    if goal_candidates.ndim == 1:
        goal_candidates = (
            goal_candidates.reshape(1, -1)
        )

    nq = int(q_start.size)
    joint_range = (
        np.asarray(cfg.qPlanMax, dtype=float)
        - np.asarray(cfg.qPlanMin, dtype=float)
    )
    guides = []
    number_of_goals = min(
        int(goal_candidates.shape[0]),
        6,
    )
    alpha_values = [0.25, 0.50, 0.75]

    for goal_index in range(number_of_goals):
        q_goal = goal_candidates[
            goal_index,
            :
        ]

        for alpha in alpha_values:
            guides.append(
                (1.0 - alpha) * q_start
                + alpha * q_goal
            )

        midpoint = 0.5 * (
            q_start + q_goal
        )
        normalized_detours = np.zeros(
            (8, nq),
            dtype=float,
        )

        if nq >= 3:
            normalized_detours[0, 1] = 0.14
            normalized_detours[1, 1] = -0.14
            normalized_detours[2, 2] = 0.14
            normalized_detours[3, 2] = -0.14
            normalized_detours[4, [1, 2]] = [
                0.12,
                -0.12,
            ]
            normalized_detours[5, [1, 2]] = [
                -0.12,
                0.12,
            ]
            normalized_detours[6, [0, 2]] = [
                0.10,
                0.10,
            ]
            normalized_detours[7, [0, 2]] = [
                -0.10,
                -0.10,
            ]

        for detour_index in range(8):
            guides.append(
                midpoint
                + normalized_detours[
                    detour_index,
                    :
                ]
                * joint_range
            )

    if not guides:
        return np.zeros(
            (0, nq),
            dtype=float,
        )

    guide_matrix = np.vstack(guides)
    guide_matrix = np.minimum(
        np.asarray(
            cfg.qPlanMax,
            dtype=float,
        ).reshape(1, -1),
        np.maximum(
            np.asarray(
                cfg.qPlanMin,
                dtype=float,
            ).reshape(1, -1),
            guide_matrix,
        ),
    )
    guide_matrix = _stable_unique_rows(
        guide_matrix,
        decimals=12,
    )

    maximum_guide_count = 24
    if (
        guide_matrix.shape[0]
        > maximum_guide_count
    ):
        keep = np.unique(
            np.round(
                np.linspace(
                    0,
                    guide_matrix.shape[0] - 1,
                    maximum_guide_count,
                )
            ).astype(int)
        )
        guide_matrix = guide_matrix[
            keep,
            :
        ]

    return guide_matrix


def make_fast_options(options):
    """
    将世界目标入口参数映射给 plan_rrt_trajectory_fast。
    """
    names = [
        "maxIterations",
        "randomSeed",
        "searchResolutionScale",
        "maximumSearchJointStep",
        "searchStepSize",
        "adaptivePartialExtension",
        "minimumPartialProgress",
        "guideConfigurations",
        "startRetractionOffsets",
        "guideSampleRate",
        "oppositeTreeSampleRate",
        "repairSampleRate",
        "informedSampleRate",
        "informedCorridorRadius",
        "localTreeSampleRate",
        "localTreeSampleRadius",
        "maximumGoalBias",
        "repairRadius",
        "repairQueueLimit",
        "repairsPerFailure",
        "useLowDiscrepancySampling",
        "adaptiveStepReduction",
        "minimumAdaptiveStep",
        "failurePenaltyDistance",
        "maximumFailurePenaltyCount",
        "duplicateNodeTolerance",
        "shortcutAttempts",
        "shortcutTimeBudget",
        "rawValidationTimeBudget",
        "minimumTailTime",
        "minimumShortcutTime",
        "minimumSmoothingTime",
        "smoothSampleCount",
        "controlPointStep",
        "smoothingRefinementFactors",
        "smoothingValidationTimeBudget",
        "fallbackToShortcut",
        "requireC2Cubic",
        "maximumSmoothedLengthRatio",
        "nonlocalRepeatTolerance",
        "maximumExecutionTime",
        "enforceMaximumExecutionTime",
        "preferTOPPRA",
        "sampleTime",
        "autoScaleIfInfeasible",
        "timeScaleSafetyFactor",
        "limitSafetyFactor",
        "solverSamples",
        "checkToppCollision",
        "checkFinalControlCollision",
        "finalCollisionTimeBudget",
        "useMultiGoalForest",
        "useCombinedFastSearchCollision",
        "storeTrees",
        "returnSimulinkInput",
        "printSummary",
    ]

    fast_options = ConfigNode()
    for name in names:
        setattr(
            fast_options,
            name,
            getattr(options, name),
        )

    fast_options.smoothingMethod = (
        degree_to_method(
            options.smoothDegree
        )
    )
    fast_options.desiredTime = (
        options.desiredTrajectoryTime
    )

    # IK 阶段已经准备/确认 Pinocchio 快速后端。
    fast_options.enableFixedBaseCollisionFastPath = (
        False
    )
    fast_options.failOnError = False
    return fast_options


def plan_goal_candidate_portfolio(
    q_start,
    goal_candidates,
    cfg,
    obstacle,
    options,
    remaining_total_time,
    trajectory_planner=None,
):
    """
    所有 IK 目标作为同一多目标森林根，共享一次 RRT 搜索预算。
    """
    portfolio_start = time.time()
    portfolio = ConfigNode()
    portfolio.selectedGoalCandidateIndex = (
        float("nan")
    )
    portfolio.selectedGoalCandidatePythonIndex = (
        float("nan")
    )
    portfolio.failureReason = (
        "no_goal_candidate_attempted"
    )
    portfolio.directConnectionReports = []
    portfolio.trajectoryAttempts = []

    trajectory = empty_trajectory(cfg)
    trajectory_report = ConfigNode.from_mapping(
        {
            "success": False,
            "message":
                "No RRT goal candidate was attempted.",
        }
    )

    base_fast_options = make_fast_options(
        options
    )
    automatic_guides = (
        build_automatic_guide_configurations(
            q_start,
            goal_candidates,
            cfg,
        )
    )
    combined_guides = np.vstack(
        [
            np.asarray(
                options.guideConfigurations,
                dtype=float,
            ).reshape(-1, int(cfg.nq)),
            automatic_guides,
        ]
    )
    base_fast_options.guideConfigurations = (
        _stable_unique_rows(
            combined_guides,
            decimals=12,
        )
    )

    remaining_search_time = min(
        float(options.rrtTimeBudget),
        float(remaining_total_time)
        - _elapsed(portfolio_start)
        - float(options.postprocessReserve),
    )

    if remaining_search_time <= 0.05:
        portfolio.failureReason = (
            "shared_rrt_time_budget_exhausted"
        )
        return (
            trajectory,
            trajectory_report,
            portfolio,
        )

    call_remaining_total = (
        float(remaining_total_time)
        - _elapsed(portfolio_start)
    )

    fast_options = base_fast_options.copy()
    fast_options.rrtTimeBudget = (
        remaining_search_time
    )
    fast_options.postprocessReserve = min(
        float(options.postprocessReserve),
        max(
            0.05,
            call_remaining_total - 0.05,
        ),
    )
    fast_options.maxTotalTime = min(
        call_remaining_total,
        remaining_search_time
        + fast_options.postprocessReserve,
    )
    fast_options.randomSeed = (
        options.randomSeed
    )
    fast_options.useMultiGoalForest = True

    trajectory_planner = resolve_callable(
        trajectory_planner,
        ".trajectory_planner_fast",
        "plan_rrt_trajectory_fast",
        "plan_rrt_trajectory_fast",
    )

    candidate_trajectory, candidate_report = (
        trajectory_planner(
            q_start,
            goal_candidates,
            cfg,
            obstacle,
            fast_options,
        )
    )

    selected_python_index = _get_field(
        candidate_report,
        "selectedGoalCandidatePythonIndex",
        float("nan"),
    )
    selected_matlab_index = _get_field(
        candidate_report,
        "selectedGoalCandidateIndex",
        float("nan"),
    )

    if np.isfinite(float(selected_python_index)):
        selected_python_index = int(
            selected_python_index
        )
        selected_matlab_index = (
            selected_python_index + 1
        )
    elif np.isfinite(float(selected_matlab_index)):
        selected_matlab_index = int(
            selected_matlab_index
        )
        selected_python_index = (
            selected_matlab_index - 1
        )

    attempt = ConfigNode()
    attempt.attemptIndex = 1
    attempt.goalIndex = selected_matlab_index
    attempt.goalPythonIndex = (
        selected_python_index
    )
    attempt.rrtBudget = (
        remaining_search_time
    )
    attempt.report = candidate_report
    portfolio.trajectoryAttempts.append(
        attempt
    )

    trajectory_report = candidate_report
    portfolio.failureReason = str(
        _get_field(
            candidate_report,
            "message",
            "trajectory_planner_failed",
        )
    )

    if bool(
        _get_field(
            candidate_report,
            "success",
            False,
        )
    ):
        trajectory = candidate_trajectory
        portfolio.selectedGoalCandidateIndex = (
            selected_matlab_index
        )
        portfolio.selectedGoalCandidatePythonIndex = (
            selected_python_index
        )
        portfolio.failureReason = ""

    return (
        trajectory,
        trajectory_report,
        portfolio,
    )


def _print_ik_branch_summary(
    q_start,
    q_goal,
    ik_result,
    goal_candidates,
    cfg,
):
    base_joint_delta = abs(
        float(q_goal[0] - q_start[0])
    )
    joint_delta = np.arctan2(
        np.sin(q_goal - q_start),
        np.cos(q_goal - q_start),
    )
    joint_range = (
        np.asarray(cfg.qPlanMax, dtype=float)
        - np.asarray(cfg.qPlanMin, dtype=float)
    )
    normalized_joint_distance = float(
        np.linalg.norm(
            joint_delta / joint_range
        )
    )
    same_base_branch = bool(
        base_joint_delta
        <= float(
            cfg.ik.preferredBaseBranchChange
        )
    )

    ik_result.baseJointDelta = (
        base_joint_delta
    )
    ik_result.baseJointDeltaDeg = float(
        np.rad2deg(base_joint_delta)
    )
    ik_result.sameBaseBranch = (
        same_base_branch
    )
    ik_result.jointDelta = (
        joint_delta.copy()
    )
    ik_result.jointDeltaDeg = np.rad2deg(
        joint_delta
    )
    ik_result.normalizedJointDistance = (
        normalized_joint_distance
    )

    print("")
    print("========== IK分支检查 ==========")
    print(
        "qStart(1)：{:.3f} deg".format(
            np.rad2deg(q_start[0])
        )
    )
    print(
        "qGoal(1)：{:.3f} deg".format(
            np.rad2deg(q_goal[0])
        )
    )
    print(
        "第一关节变化：{:.3f} deg".format(
            np.rad2deg(base_joint_delta)
        )
    )
    print(
        "全部关节最短变化：{} deg".format(
            np.array2string(
                np.rad2deg(joint_delta),
                precision=4,
            )
        )
    )
    print(
        "归一化关节距离：{:.5f}".format(
            normalized_joint_distance
        )
    )
    print(
        "是否为相近基座分支：{}".format(
            int(same_base_branch)
        )
    )
    print(
        "IK位置误差：{:.6e} m".format(
            float(ik_result.positionError)
        )
    )
    print(
        "IK姿态误差：{:.6f} deg".format(
            np.rad2deg(
                float(
                    ik_result.orientationError
                )
            )
        )
    )
    print(
        "IK尝试/无碰撞独立解/目标森林根：{} / {} / {}".format(
            int(
                _get_field(
                    ik_result,
                    "attemptedPairs",
                    0,
                )
            ),
            int(
                _get_field(
                    ik_result,
                    "uniqueCollisionFreeCount",
                    0,
                )
            ),
            int(goal_candidates.shape[0]),
        )
    )
    print(
        "IK耗时：{:.3f} s".format(
            float(ik_result.elapsedTime)
        )
    )


def plan_world_target_rrt(
    cfg,
    obstacle,
    q_start,
    target_world_tcp,
    options=None,
):
    """
    世界 TCP 目标在线规划总入口。

    可选依赖覆盖：
        options.workspaceChecker
        options.fastCollisionPreparer
        options.trajectoryPlanner
    """
    options = apply_world_target_defaults(
        options,
        cfg,
    )
    q_start = np.asarray(
        q_start,
        dtype=float,
    ).reshape(-1)
    target_world_tcp = np.asarray(
        target_world_tcp,
        dtype=float,
    ).reshape(4, 4)

    result = initialize_result(
        cfg,
        q_start,
        target_world_tcp,
        options,
    )
    total_start = time.time()

    try:
        # 1. 起点有效性。
        if hasattr(obstacle, "is_state_valid"):
            start_valid, start_detail = (
                obstacle.is_state_valid(q_start)
            )
        else:
            from .state_validity import (
                rrt_state_valid,
            )
            start_valid, start_detail = (
                rrt_state_valid(
                    q_start,
                    obstacle,
                )
            )

        result.startDetail = start_detail

        if not start_valid:
            result.reason = (
                "invalid_start:{}"
            ).format(start_detail.reason)
            result.computationTime = _elapsed(
                total_start
            )
            return result

        # 2. 工作空间几何先验。
        workspace_checker = resolve_callable(
            _get_field(
                options,
                "workspaceChecker",
                None,
            ),
            ".workspace_checks",
            "check_goal_workspace",
            "check_goal_workspace",
        )
        workspace_report = workspace_checker(
            cfg,
            obstacle,
            target_world_tcp,
        )
        result.workspace = workspace_report

        if not bool(workspace_report.accepted):
            result.reason = (
                "goal_workspace_rejected:{}"
            ).format(workspace_report.reason)

            tool_obstacle_name = str(
                _get_field(
                    workspace_report,
                    "toolObstacleName",
                    "",
                )
            )
            if tool_obstacle_name:
                result.reason = "{}:{}".format(
                    result.reason,
                    tool_obstacle_name,
                )

            result.computationTime = _elapsed(
                total_start
            )
            result.withinComputationTimeTarget = (
                True
            )
            return result

        ik_obstacle = obstacle

        if bool(
            options.enableFixedBaseCollisionFastPath
        ):
            fast_preparer = resolve_callable(
                _get_field(
                    options,
                    "fastCollisionPreparer",
                    None,
                ),
                ".collision_fast_mode",
                "prepare_collision_fast_mode",
                "prepare_collision_fast_mode",
            )
            (
                ik_obstacle,
                fast_collision_report,
            ) = fast_preparer(
                ik_obstacle,
                q_start,
            )
        else:
            fast_collision_report = (
                ConfigNode.from_mapping(
                    {
                        "requested": False,
                        "enabled": False,
                        "reason":
                            "disabled_by_option",
                    }
                )
            )

        result.fastCollisionReport = (
            fast_collision_report
        )

        # 3. 世界目标 IK。
        stage_start = time.time()
        ik_options = options.ik.copy()
        ik_options.initialGuess = (
            q_start.copy()
        )
        ik_options.obstacle = ik_obstacle
        ik_options.randomSeed = (
            options.randomSeed
        )
        ik_options.maxSolveTime = min(
            float(ik_options.maxSolveTime),
            float(options.ikTimeBudget),
        )

        from .inverse_kinematics import e03_ik

        q_goal, ik_result = e03_ik(
            cfg,
            target_world_tcp,
            ik_options,
        )

        result.stageTime.ik = _elapsed(
            stage_start
        )
        result.ik = ik_result

        if not bool(ik_result.success):
            result.reason = "ik_failed:{}".format(
                ik_result.reason
            )
            result.computationTime = _elapsed(
                total_start
            )
            result.withinComputationTimeTarget = (
                result.computationTime
                <= float(
                    options.maxComputationTime
                )
            )
            return result

        raw_goal_candidates = _get_field(
            ik_result,
            "goalCandidates",
            None,
        )

        if raw_goal_candidates is None or np.asarray(
            raw_goal_candidates
        ).size == 0:
            goal_candidates = np.asarray(
                q_goal,
                dtype=float,
            ).reshape(1, -1)
        else:
            goal_candidates = np.asarray(
                raw_goal_candidates,
                dtype=float,
            )
            if goal_candidates.ndim == 1:
                goal_candidates = (
                    goal_candidates.reshape(1, -1)
                )

        (
            goal_candidates,
            source_indices,
        ) = select_diverse_goal_portfolio(
            goal_candidates,
            q_start,
            cfg.rrt.distanceWeight,
            options.maxGoalCandidates,
        )

        (
            goal_candidates,
            branch_order,
        ) = prioritize_base_branches(
            goal_candidates,
            q_start,
            cfg,
        )
        source_indices = source_indices[
            branch_order
        ]

        for field_name in (
            "goalCandidateAttemptIndices",
            "goalCandidateScores",
        ):
            current = _get_field(
                result.ik,
                field_name,
                None,
            )
            if current is not None and np.asarray(
                current
            ).size > 0:
                _set_field(
                    result.ik,
                    field_name,
                    np.asarray(current)[
                        source_indices
                    ],
                )

        transforms = _get_field(
            result.ik,
            "goalCandidateTransforms",
            None,
        )
        if transforms is not None and np.asarray(
            transforms
        ).size > 0:
            transforms = np.asarray(
                transforms,
                dtype=float,
            )
            result.ik.goalCandidateTransforms = (
                transforms[:, :, source_indices]
            )

        result.ik.goalCandidates = (
            goal_candidates.copy()
        )
        result.goalCandidates = (
            goal_candidates.copy()
        )
        result.qGoal = (
            goal_candidates[0, :].copy()
        )
        q_goal = result.qGoal

        # 始终计算分支诊断；仅按配置决定是否打印。
        base_joint_delta = abs(
            float(q_goal[0] - q_start[0])
        )
        joint_delta = np.arctan2(
            np.sin(q_goal - q_start),
            np.cos(q_goal - q_start),
        )
        joint_range = (
            np.asarray(cfg.qPlanMax, dtype=float)
            - np.asarray(cfg.qPlanMin, dtype=float)
        )
        ik_result.baseJointDelta = base_joint_delta
        ik_result.baseJointDeltaDeg = float(
            np.rad2deg(base_joint_delta)
        )
        ik_result.sameBaseBranch = bool(
            base_joint_delta
            <= float(
                cfg.ik.preferredBaseBranchChange
            )
        )
        ik_result.jointDelta = joint_delta.copy()
        ik_result.jointDeltaDeg = np.rad2deg(
            joint_delta
        )
        ik_result.normalizedJointDistance = float(
            np.linalg.norm(
                joint_delta / joint_range
            )
        )

        if bool(options.printSummary):
            _print_ik_branch_summary(
                q_start,
                q_goal,
                ik_result,
                goal_candidates,
                cfg,
            )

        remaining_time = (
            float(options.maxComputationTime)
            - _elapsed(total_start)
        )

        if (
            remaining_time
            <= float(
                options.minimumTrajectoryPlanningBudget
            )
        ):
            result.reason = (
                "time_budget_exhausted_after_ik"
            )
            result.computationTime = _elapsed(
                total_start
            )
            return result

        # 4. 多目标 RRT 到均匀控制轨迹。
        trajectory_stage_start = time.time()

        (
            trajectory,
            trajectory_report,
            portfolio_report,
        ) = plan_goal_candidate_portfolio(
            q_start,
            goal_candidates,
            cfg,
            ik_obstacle,
            options,
            remaining_time,
            trajectory_planner=_get_field(
                options,
                "trajectoryPlanner",
                None,
            ),
        )

        result.stageTime.trajectoryPlanning = (
            _elapsed(trajectory_stage_start)
        )
        result.directConnectionReports = (
            portfolio_report.directConnectionReports
        )
        result.trajectoryAttempts = (
            portfolio_report.trajectoryAttempts
        )
        result.selectedGoalCandidateIndex = (
            portfolio_report.selectedGoalCandidateIndex
        )
        result.selectedGoalCandidatePythonIndex = (
            portfolio_report.selectedGoalCandidatePythonIndex
        )

        selected_python_index = (
            result.selectedGoalCandidatePythonIndex
        )

        if np.isfinite(
            float(selected_python_index)
        ):
            selected_python_index = int(
                selected_python_index
            )
            result.qGoal = goal_candidates[
                selected_python_index,
                :
            ].copy()
            q_goal = result.qGoal
            result.ik.selectedGoalCandidateIndex = (
                selected_python_index + 1
            )
            result.ik.selectedGoalCandidatePythonIndex = (
                selected_python_index
            )

            attempt_indices = _get_field(
                result.ik,
                "goalCandidateAttemptIndices",
                None,
            )

            if (
                attempt_indices is not None
                and len(attempt_indices)
                > selected_python_index
            ):
                # inverse_kinematics.py 保留 MATLAB 1-based attempt index。
                selected_attempt_index = int(
                    attempt_indices[
                        selected_python_index
                    ]
                )
                python_attempt_index = (
                    selected_attempt_index - 1
                )

                if (
                    python_attempt_index >= 0
                    and python_attempt_index
                    < len(result.ik.attempts)
                ):
                    selected_attempt = (
                        result.ik.attempts[
                            python_attempt_index
                        ]
                    )
                    result.ik.selectedAttemptIndex = (
                        selected_attempt_index
                    )
                    result.ik.selectedAttemptPythonIndex = (
                        python_attempt_index
                    )
                    result.ik.q = np.asarray(
                        selected_attempt.q,
                        dtype=float,
                    ).copy()
                    result.ik.selectedTWorldTCPGoal = (
                        np.asarray(
                            selected_attempt.TWorldTCPGoal,
                            dtype=float,
                        ).copy()
                    )
                    result.ik.selectedApproachTilt = (
                        selected_attempt.approachTilt
                    )
                    result.ik.selectedToolRoll = (
                        selected_attempt.toolRoll
                    )
                    result.ik.selectedOrientationDeviation = (
                        selected_attempt.orientationDeviation
                    )
                    result.ik.positionError = (
                        selected_attempt.positionError
                    )
                    result.ik.orientationError = (
                        selected_attempt.orientationError
                    )
                    result.ik.stateValid = (
                        selected_attempt.stateValid
                    )
                    result.ik.stateDetail = (
                        selected_attempt.stateDetail
                    )

        result.trajectoryReport = (
            trajectory_report
        )
        result.rrtInfo = _get_field(
            trajectory_report,
            "rrtInfo",
            None,
        )
        result.shortcutReport = _get_field(
            trajectory_report,
            "shortcutReport",
            None,
        )
        result.smoothingReport = _get_field(
            trajectory_report,
            "smoothingReport",
            None,
        )
        result.timeReport = _get_field(
            trajectory_report,
            "timeReport",
            None,
        )
        result.resampleReport = _get_field(
            trajectory_report,
            "resampleReport",
            None,
        )
        result.rawPath = np.asarray(
            _get_field(
                trajectory_report,
                "rawPath",
                np.zeros(
                    (0, int(cfg.nq)),
                    dtype=float,
                ),
            ),
            dtype=float,
        )
        result.shortPath = np.asarray(
            _get_field(
                trajectory_report,
                "shortcutPath",
                np.zeros(
                    (0, int(cfg.nq)),
                    dtype=float,
                ),
            ),
            dtype=float,
        )
        result.finalPath = np.asarray(
            _get_field(
                trajectory_report,
                "finalGeometricPath",
                np.zeros(
                    (0, int(cfg.nq)),
                    dtype=float,
                ),
            ),
            dtype=float,
        )

        if not bool(
            _get_field(
                trajectory_report,
                "success",
                False,
            )
        ):
            result.reason = (
                "trajectory_planning_failed:{}"
            ).format(
                portfolio_report.failureReason
            )
            result.computationTime = _elapsed(
                total_start
            )
            result.withinComputationTimeTarget = (
                result.computationTime
                <= float(
                    options.maxComputationTime
                )
            )
            return result

        # 5. 统一成功输出。
        result.rawPath = np.asarray(
            trajectory_report.rawPath,
            dtype=float,
        ).copy()
        result.shortPath = np.asarray(
            trajectory_report.shortcutPath,
            dtype=float,
        ).copy()
        result.finalPath = np.asarray(
            trajectory_report.finalGeometricPath,
            dtype=float,
        ).copy()
        result.trajectory = trajectory
        result.time = np.asarray(
            trajectory.time,
            dtype=float,
        ).reshape(-1).copy()
        result.q = np.asarray(
            trajectory.q,
            dtype=float,
        ).copy()
        result.dq = np.asarray(
            trajectory.dq,
            dtype=float,
        ).copy()
        result.ddq = np.asarray(
            trajectory.ddq,
            dtype=float,
        ).copy()

        simulink_input = _get_field(
            trajectory_report,
            "simulinkInput",
            None,
        )
        if simulink_input is not None:
            result.simulinkInput = (
                simulink_input
            )

        from .forward_kinematics import e03_fk
        result.goalFK = e03_fk(
            cfg,
            trajectory.q[-1, :],
        )

        result.computationTime = _elapsed(
            total_start
        )
        result.withinComputationTimeTarget = (
            result.computationTime
            <= float(
                options.maxComputationTime
            )
        )

        if not result.withinComputationTimeTarget:
            result.reason = (
                "computation_time_target_exceeded"
            )
            return result

        result.success = True
        result.reason = "success"
        return result

    except MissingPlannerDependency as exc:
        result.reason = (
            "missing_dependency:{}"
        ).format(exc.dependency_name)
        result.dependencyError = str(exc)
        result.computationTime = _elapsed(
            total_start
        )
        result.withinComputationTimeTarget = (
            result.computationTime
            <= float(
                options.maxComputationTime
            )
        )
        return result

    except Exception as exc:
        result.reason = (
            "world_target_planner_exception"
        )
        result.exceptionMessage = str(exc)
        result.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        result.computationTime = _elapsed(
            total_start
        )

        if bool(
            getattr(
                cfg.runtime,
                "failOnError",
                False,
            )
        ):
            raise

        return result


# MATLAB 名称兼容别名。
selectDiverseGoalPortfolio = select_diverse_goal_portfolio
prioritizeBaseBranches = prioritize_base_branches
jointMotionTimeLowerBound = joint_motion_time_lower_bound
buildAutomaticGuideConfigurations = build_automatic_guide_configurations
makeFastOptions = make_fast_options
planGoalCandidatePortfolio = plan_goal_candidate_portfolio
initializeResult = initialize_result
emptyTrajectory = empty_trajectory
applyDefaults = apply_world_target_defaults
degreeToMethod = degree_to_method
planWorldTargetRRT = plan_world_target_rrt
