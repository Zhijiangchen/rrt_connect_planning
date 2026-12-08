#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E03 多种子、多目标分支逆运动学统一接口。

对应 MATLAB 文件：
    au_i5_ik.m

推荐名称：
    e03_ik(cfg, target_world, options=None)

兼容名称：
    au_i5_ik(cfg, target_world, options=None)

输入形式：
    1. 完整世界位姿 4×4：
        q, result = e03_ik(cfg, T_world_tcp_goal, options)

    2. 世界位置 [x,y,z]：
        options["targetRPYWorld"] = [roll,pitch,yaw]
        q, result = e03_ik(cfg, xyz_world, options)

    3. 只给世界位置且不指定 targetRPYWorld：
        保持 initialGuess 对应的 TCP 世界姿态。

核心迁移：
    MATLAB inverseKinematics
        -> Pinocchio closed-loop IK / damped least squares

    getTransform / au_i5_fk
        -> e03_fk

    analyticalInverseKinematics 生成的 MATLAB 函数
        -> 可选 Python 解析 IK 提供器；
           若模块不存在，自动使用 Pinocchio 数值 IK。

    RRT_StateValid(q, obstacle)
        -> options.stateValidityCallback(q)
           或 obstacle.is_state_valid(q)

严格验收合同：
    Pinocchio 数值求解器报告“收敛”并不直接等于最终成功。每个候选仍需：
        1. 使用 e03_fk 再计算世界位姿误差；
        2. 满足 cfg.qPlanMin/cfg.qPlanMax；
        3. 若提供状态有效性回调，必须通过碰撞/间隙检查；
        4. 去重和排序后才进入 goalCandidates。

Pinocchio 数值 IK：
    误差在当前 TCP 局部坐标系中计算：
        current_M_goal = inverse(model_M_tcp) * model_M_tcp_goal
        error = log6(current_M_goal)

    任务 Jacobian：
        J_task = -Jlog6(inverse(current_M_goal)) * J_frame

    阻尼最小二乘：
        v = -J_w^T (J_w J_w^T + lambda I)^(-1) e_w

    配置更新：
        q_next = integrate(model, q, dt*v)

兼容目标：
    ROS Melodic / Python 2.7 / Pinocchio 2.x
    ROS Noetic  / Python 3   / Pinocchio 2.x
    新版 Pinocchio 3.x
"""

from __future__ import absolute_import, division, print_function

import importlib
import math
import time

import numpy as np
import pinocchio as pin

from .config_node import ConfigNode
from .forward_kinematics import e03_fk
from .kinematics_utils import (
    as_vector,
    local_rotation_transform,
    matlab_pose_weights_to_pinocchio,
    matrix_to_se3,
    pose_matrix_from_xyz_rpy,
    rotation_angle_error,
    rotation_to_rpy,
    se3_to_matrix,
    validate_homogeneous_transform,
    wrapped_joint_difference,
)


def _copy_value(value):
    """复制数组和 ConfigNode，避免调用参数被函数内部修改。"""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, ConfigNode):
        return value.copy()
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_value(item) for item in value)
    return value


def _require_field(data, name, owner):
    """对应 MATLAB requireField(data,name,owner)。"""
    if data is None or not hasattr(data, name):
        raise ValueError(
            "{} is missing required field '{}'.".format(owner, name)
        )

    value = getattr(data, name)
    if value is None:
        raise ValueError(
            "{} field '{}' cannot be None.".format(owner, name)
        )

    return value


def _options_to_node(options):
    if options is None:
        return ConfigNode()

    if isinstance(options, ConfigNode):
        return options.copy()

    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)

    raise TypeError("options must be dict, ConfigNode or None.")


def apply_defaults(cfg, options=None):
    """
    对应 MATLAB applyDefaults(cfg,options)。

    cfg.ik 是算法默认值的唯一来源；options 只覆盖本次调用。
    """
    options = _options_to_node(options)

    if not hasattr(options, "initialGuess") or options.initialGuess is None:
        options.initialGuess = np.asarray(
            cfg.qHome, dtype=float
        ).reshape(-1).copy()

    if not hasattr(options, "targetRPYWorld"):
        options.targetRPYWorld = None

    option_names = [
        "weights",
        "maxSeedConfigurations",
        "maxAttempts",
        "exactPoseSeedCount",
        "randomSeed",
        "positionTolerance",
        "orientationTolerance",
        "jointTolerance",
        "allowRandomRestart",
        "returnFirstValid",
        "maxIterations",
        "solutionTolerance",
        "allowEquivalentToolRoll",
        "localToolRollCandidates",
        "allowAdaptiveApproach",
        "localApproachTiltPairs",
        "useLowDiscrepancySeeds",
        "deduplicationTolerance",
        "maxGoalCandidates",
        "useAnalyticalIK",
        "analyticalFunctionName",
        "analyticalTimeFraction",
        "analyticalMaximumTargetVariants",
        "analyticalMaximumSolutionsPerVariant",
        "analyticalBackend",
        "analyticalMoveItService",
        "analyticalMoveItPlanningGroup",
        "analyticalIKFastBaseLink",
        "analyticalIKFastTipLink",
        "analyticalServiceWaitTimeout",
        "analyticalServiceSolveTimeout",
        "numericReserveTime",
        "exactDuplicateTolerance",
        "allowPositionOnlyFallback",
        "alwaysAugmentPositionOnly",
        "positionOnlyReserveTime",
        "positionOnlyWeights",
        "score",
        # Pinocchio 数值 IK 专用参数。
        "pinocchioDamping",
        "pinocchioIntegrationStep",
        "pinocchioMaximumVelocityNorm",
        "pinocchioStagnationTolerance",
        "pinocchioStagnationIterations",
    ]

    for option_name in option_names:
        if (
            not hasattr(options, option_name)
            or getattr(options, option_name) is None
        ):
            setattr(
                options,
                option_name,
                _copy_value(
                    _require_field(cfg.ik, option_name, "cfg.ik")
                ),
            )

    # 兼容旧调用中的 numberOfSeeds。
    if (
        hasattr(options, "numberOfSeeds")
        and options.numberOfSeeds is not None
    ):
        options.maxSeedConfigurations = int(
            options.numberOfSeeds
        )

    if (
        not hasattr(options, "maxSolveTime")
        or options.maxSolveTime is None
    ):
        options.maxSolveTime = float(
            _require_field(
                cfg.planning, "ikTime", "cfg.planning"
            )
        )

    # 未来碰撞模块的接口。当前可以传：
    #   stateValidityCallback(q) -> bool
    # 或：
    #   stateValidityCallback(q) -> (bool, detail)
    if not hasattr(options, "stateValidityCallback"):
        options.stateValidityCallback = None

    # 保留 MATLAB options.obstacle 字段兼容性。
    if not hasattr(options, "obstacle"):
        options.obstacle = None

    # 可直接传入解析求解器 callable；优先级高于 analyticalFunctionName。
    if not hasattr(options, "analyticalSolver"):
        options.analyticalSolver = None

    options.initialGuess = as_vector(
        options.initialGuess, "options.initialGuess", int(cfg.nq)
    )
    options.weights = as_vector(
        options.weights, "options.weights", 6
    )
    options.positionOnlyWeights = as_vector(
        options.positionOnlyWeights,
        "options.positionOnlyWeights",
        6,
    )

    if np.any(options.weights < 0.0):
        raise ValueError("options.weights must be non-negative.")

    if np.any(options.positionOnlyWeights < 0.0):
        raise ValueError(
            "options.positionOnlyWeights must be non-negative."
        )

    if int(options.maxSeedConfigurations) < 1:
        raise ValueError(
            "options.maxSeedConfigurations must be positive."
        )

    if int(options.maxAttempts) < 1:
        raise ValueError("options.maxAttempts must be positive.")

    if int(options.exactPoseSeedCount) < 1:
        raise ValueError(
            "options.exactPoseSeedCount must be positive."
        )

    if float(options.positionTolerance) <= 0.0:
        raise ValueError(
            "options.positionTolerance must be positive."
        )

    if float(options.orientationTolerance) <= 0.0:
        raise ValueError(
            "options.orientationTolerance must be positive."
        )

    if float(options.jointTolerance) < 0.0:
        raise ValueError(
            "options.jointTolerance must be non-negative."
        )

    if float(options.maxSolveTime) <= 0.0:
        raise ValueError(
            "options.maxSolveTime must be positive."
        )

    bool_fields = [
        "returnFirstValid",
        "allowRandomRestart",
        "allowEquivalentToolRoll",
        "allowAdaptiveApproach",
        "allowPositionOnlyFallback",
        "alwaysAugmentPositionOnly",
        "useLowDiscrepancySeeds",
        "useAnalyticalIK",
    ]
    for field_name in bool_fields:
        value = getattr(options, field_name)
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(
                "options.{} must be boolean.".format(field_name)
            )

    local_tilts = np.asarray(
        options.localApproachTiltPairs,
        dtype=float,
    )
    if local_tilts.size == 0:
        local_tilts = np.zeros((0, 2), dtype=float)
    elif local_tilts.ndim == 1:
        local_tilts = local_tilts.reshape(1, -1)

    if (
        local_tilts.ndim != 2
        or local_tilts.shape[1] != 2
        or not np.all(np.isfinite(local_tilts))
    ):
        raise ValueError(
            "options.localApproachTiltPairs must be finite N×2."
        )
    options.localApproachTiltPairs = local_tilts

    local_rolls = np.asarray(
        options.localToolRollCandidates,
        dtype=float,
    ).reshape(-1)
    if not np.all(np.isfinite(local_rolls)):
        raise ValueError(
            "options.localToolRollCandidates contains NaN or Inf."
        )
    options.localToolRollCandidates = local_rolls

    if int(options.maxGoalCandidates) < 1:
        raise ValueError(
            "options.maxGoalCandidates must be positive."
        )

    if float(options.deduplicationTolerance) <= 0.0:
        raise ValueError(
            "options.deduplicationTolerance must be positive."
        )

    if (
        float(options.positionOnlyReserveTime) <= 0.0
        or float(options.positionOnlyReserveTime)
        >= float(options.maxSolveTime)
    ):
        raise ValueError(
            "Position-only reserve time must lie in (0,maxSolveTime)."
        )

    if (
        float(options.analyticalTimeFraction) <= 0.0
        or float(options.analyticalTimeFraction) >= 1.0
        or int(options.analyticalMaximumTargetVariants) < 1
        or int(options.analyticalMaximumSolutionsPerVariant) < 1
        or float(options.numericReserveTime) <= 0.0
        or float(options.numericReserveTime)
        >= float(options.maxSolveTime)
        or float(options.exactDuplicateTolerance) <= 0.0
    ):
        raise ValueError(
            "Analytical IK scheduling parameters are inconsistent."
        )

    if int(options.maxIterations) < 1:
        raise ValueError("options.maxIterations must be positive.")

    if float(options.solutionTolerance) <= 0.0:
        raise ValueError(
            "options.solutionTolerance must be positive."
        )

    if float(options.pinocchioDamping) <= 0.0:
        raise ValueError(
            "options.pinocchioDamping must be positive."
        )

    if float(options.pinocchioIntegrationStep) <= 0.0:
        raise ValueError(
            "options.pinocchioIntegrationStep must be positive."
        )

    if float(options.pinocchioMaximumVelocityNorm) <= 0.0:
        raise ValueError(
            "options.pinocchioMaximumVelocityNorm must be positive."
        )

    if float(options.pinocchioStagnationTolerance) < 0.0:
        raise ValueError(
            "options.pinocchioStagnationTolerance must be non-negative."
        )

    if int(options.pinocchioStagnationIterations) < 1:
        raise ValueError(
            "options.pinocchioStagnationIterations must be positive."
        )

    required_score_fields = [
        "jointDistance",
        "jointLimit",
        "poseResidual",
        "orientationDeviation",
    ]
    for field_name in required_score_fields:
        if not hasattr(options.score, field_name):
            raise ValueError(
                "options.score is missing '{}'.".format(field_name)
            )
        value = float(getattr(options.score, field_name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(
                "options.score.{} must be finite and non-negative.".format(
                    field_name
                )
            )

    if options.targetRPYWorld is not None:
        options.targetRPYWorld = as_vector(
            options.targetRPYWorld,
            "options.targetRPYWorld",
            3,
        )

    options._cfg = cfg
    return options


def resolve_target_transform(cfg, target_world, options):
    """
    对应 MATLAB resolveTargetTransform。

    返回世界坐标中的 4×4 TWorldTCPGoal。
    """
    target = np.asarray(target_world, dtype=float)

    if target.shape == (4, 4):
        return validate_homogeneous_transform(
            target, "target_world"
        )

    target_position = target.reshape(-1)
    if (
        target_position.size != 3
        or not np.all(np.isfinite(target_position))
    ):
        raise ValueError(
            "target_world must be a finite xyz vector or 4×4 transform."
        )

    if options.targetRPYWorld is None:
        initial_fk = e03_fk(cfg, options.initialGuess)
        target_rotation = initial_fk.TWorldTCP[0:3, 0:3]
        transform = np.eye(4, dtype=float)
        transform[0:3, 0:3] = target_rotation
        transform[0:3, 3] = target_position
        return transform

    return pose_matrix_from_xyz_rpy(
        target_position,
        options.targetRPYWorld,
    )


def _append_unique_scalar(values, value, tolerance=1.0e-14):
    for prior in values:
        if abs(float(prior) - float(value)) <= tolerance:
            return
    values.append(float(value))


def _append_unique_pair(values, pair, tolerance=1.0e-14):
    pair = np.asarray(pair, dtype=float).reshape(2)
    for prior in values:
        if np.max(
            np.abs(np.asarray(prior, dtype=float) - pair)
        ) <= tolerance:
            return
    values.append(pair.copy())


def create_target_transforms(t_requested, options):
    """
    对应 MATLAB createTargetTransforms。

    原始姿态始终第一个；之后按局部 Y 偏转、局部 X 俯仰和局部 Z
    工具滚转生成姿态变体。目标位置保持不变。
    """
    t_requested = validate_homogeneous_transform(
        t_requested, "t_requested"
    )

    requested_rolls = [0.0]
    if options.allowEquivalentToolRoll:
        for roll in options.localToolRollCandidates:
            _append_unique_scalar(requested_rolls, roll)

    requested_tilts = [np.asarray([0.0, 0.0])]
    if options.allowAdaptiveApproach:
        for pair in options.localApproachTiltPairs:
            _append_unique_pair(requested_tilts, pair)

    tilt_pairs = [np.asarray([0.0, 0.0])]
    roll_candidates = [0.0]

    # 先覆盖所有接近方向的零滚转。
    for pair in requested_tilts[1:]:
        tilt_pairs.append(pair.copy())
        roll_candidates.append(0.0)

    # 再覆盖原接近方向的其余滚转。
    for roll in requested_rolls[1:]:
        tilt_pairs.append(np.asarray([0.0, 0.0]))
        roll_candidates.append(float(roll))

    # 偏转接近轴只补充 ±90° 等效滚转。
    adaptive_rolls = []
    for requested in requested_rolls:
        if (
            abs(float(requested) - math.pi / 2.0) <= 1.0e-12
            or abs(float(requested) + math.pi / 2.0) <= 1.0e-12
        ):
            _append_unique_scalar(adaptive_rolls, requested)

    for pair in requested_tilts[1:]:
        for roll in adaptive_rolls:
            tilt_pairs.append(pair.copy())
            roll_candidates.append(float(roll))

    transforms = []
    for pair, roll in zip(tilt_pairs, roll_candidates):
        tilt_y = float(pair[0])
        tilt_x = float(pair[1])

        transform = np.dot(
            t_requested,
            local_rotation_transform(
                [0.0, 1.0, 0.0], tilt_y
            ),
        )
        transform = np.dot(
            transform,
            local_rotation_transform(
                [1.0, 0.0, 0.0], tilt_x
            ),
        )
        transform = np.dot(
            transform,
            local_rotation_transform(
                [0.0, 0.0, 1.0], roll
            ),
        )
        transforms.append(transform)

    return (
        transforms,
        np.asarray(roll_candidates, dtype=float),
        np.asarray(tilt_pairs, dtype=float).reshape(-1, 2),
    )


def _append_schedule_pair(
    schedule,
    visited,
    seed_index,
    target_index,
    maximum_pairs,
):
    if len(schedule) >= maximum_pairs:
        return False

    key = (int(seed_index), int(target_index))
    if key in visited:
        return True

    visited.add(key)
    schedule.append(key)
    return True


def create_attempt_schedule(
    number_of_seeds,
    number_of_targets,
    options,
):
    """
    对应 MATLAB createAttemptSchedule。

    返回 Python 0-based (seed_index,target_index) 列表。
    Attempt 日志字段仍转成 1-based，便于与 MATLAB 日志对照。
    """
    maximum_pairs = min(
        int(options.maxAttempts),
        int(number_of_seeds) * int(number_of_targets),
    )

    schedule = []
    visited = set()

    exact_seed_count = min(
        int(number_of_seeds),
        int(options.exactPoseSeedCount),
        maximum_pairs,
    )

    for seed_index in range(exact_seed_count):
        _append_schedule_pair(
            schedule,
            visited,
            seed_index,
            0,
            maximum_pairs,
        )

    priority_target_count = min(int(number_of_targets), 35)
    for layer in range(min(3, int(number_of_seeds))):
        for target_index in range(priority_target_count):
            seed_index = (
                target_index + 7 * layer
            ) % int(number_of_seeds)
            _append_schedule_pair(
                schedule,
                visited,
                seed_index,
                target_index,
                maximum_pairs,
            )
            if len(schedule) >= maximum_pairs:
                return schedule

    sequence_index = 0
    maximum_sequence = (
        int(number_of_seeds)
        * int(number_of_targets)
        * 2
    )
    while (
        len(schedule) < maximum_pairs
        and sequence_index < maximum_sequence
    ):
        seed_index = sequence_index % int(number_of_seeds)
        target_index = (
            37 * sequence_index
        ) % int(number_of_targets)
        _append_schedule_pair(
            schedule,
            visited,
            seed_index,
            target_index,
            maximum_pairs,
        )
        sequence_index += 1

    if len(schedule) < maximum_pairs:
        for seed_index in range(int(number_of_seeds)):
            for target_index in range(int(number_of_targets)):
                _append_schedule_pair(
                    schedule,
                    visited,
                    seed_index,
                    target_index,
                    maximum_pairs,
                )
                if len(schedule) >= maximum_pairs:
                    return schedule

    return schedule


def radical_inverse(index, base):
    """对应 MATLAB radicalInverse(index,base)。"""
    value = 0.0
    factor = 1.0 / float(base)
    index = int(index)

    while index > 0:
        digit = index % int(base)
        value += float(digit) * factor
        index = index // int(base)
        factor /= float(base)

    return value


def halton_samples(number_of_samples, dimension, offset):
    """无额外 SciPy 依赖的 Halton 低差异采样。"""
    prime_bases = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]

    if int(dimension) > len(prime_bases):
        raise ValueError(
            "Halton sampling supports at most {} dimensions.".format(
                len(prime_bases)
            )
        )

    samples = np.zeros(
        (int(number_of_samples), int(dimension)),
        dtype=float,
    )

    offset = max(0, int(math.floor(float(offset))))
    for sample_index in range(int(number_of_samples)):
        sequence_index = sample_index + 1 + offset
        for dimension_index in range(int(dimension)):
            samples[sample_index, dimension_index] = radical_inverse(
                sequence_index,
                prime_bases[dimension_index],
            )

    return samples


def _unique_rows_stable(matrix, decimals=12):
    output = []
    keys = set()

    for row in np.asarray(matrix, dtype=float):
        key = tuple(np.round(row, decimals=decimals).tolist())
        if key in keys:
            continue
        keys.add(key)
        output.append(np.asarray(row, dtype=float).copy())

    if not output:
        return np.zeros((0, matrix.shape[1]), dtype=float)

    return np.asarray(output, dtype=float)


def create_seeds(cfg, options):
    """对应 MATLAB createSeeds(cfg,options)。"""
    midpoint = (
        np.asarray(cfg.qPlanMin, dtype=float)
        + np.asarray(cfg.qPlanMax, dtype=float)
    ) / 2.0

    seeds = [
        options.initialGuess.copy(),
        np.asarray(cfg.qHome, dtype=float).reshape(-1).copy(),
        midpoint,
    ]

    branch_offsets = np.asarray(
        [
            [0.0, math.pi / 3.0, -math.pi / 2.0, 0.0, 0.0, 0.0],
            [0.0, -math.pi / 3.0, math.pi / 2.0, 0.0, 0.0, 0.0],
            [0.0, math.pi / 2.0, -math.pi / 3.0, -math.pi / 2.0, 0.0, 0.0],
            [0.0, -math.pi / 2.0, math.pi / 3.0, math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, -math.pi / 2.0, math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, math.pi / 2.0, 0.0, -math.pi / 2.0],
            [0.0, 0.0, 0.0, -math.pi / 2.0, 0.0, math.pi / 2.0],
            [0.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 4.0, math.pi / 2.0, 0.0],
            [0.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 4.0, -math.pi / 2.0, 0.0],
        ],
        dtype=float,
    )

    q_min = np.asarray(cfg.qPlanMin, dtype=float).reshape(-1)
    q_max = np.asarray(cfg.qPlanMax, dtype=float).reshape(-1)

    branch_seeds = (
        options.initialGuess.reshape(1, -1)
        + branch_offsets
    )
    branch_seeds = np.minimum(
        q_max.reshape(1, -1),
        np.maximum(q_min.reshape(1, -1), branch_seeds),
    )

    for row in branch_seeds:
        seeds.append(row.copy())

    seed_matrix = _unique_rows_stable(
        np.asarray(seeds, dtype=float),
        decimals=12,
    )

    number_to_generate = (
        int(options.maxSeedConfigurations)
        - seed_matrix.shape[0]
    )

    if number_to_generate > 0:
        if options.useLowDiscrepancySeeds:
            unit_samples = halton_samples(
                number_to_generate,
                int(cfg.nq),
                int(options.randomSeed),
            )
        else:
            random_generator = np.random.RandomState(
                int(options.randomSeed)
            )
            unit_samples = random_generator.rand(
                number_to_generate,
                int(cfg.nq),
            )

        generated = (
            q_min.reshape(1, -1)
            + unit_samples
            * (
                q_max.reshape(1, -1)
                - q_min.reshape(1, -1)
            )
        )
        seed_matrix = np.vstack([seed_matrix, generated])

    return seed_matrix[
        0:int(options.maxSeedConfigurations), :
    ].copy()


def empty_attempt():
    """对应 MATLAB emptyAttempt()。"""
    attempt = ConfigNode()
    attempt.attemptIndex = float("nan")
    attempt.source = ""
    attempt.seedIndex = float("nan")
    attempt.targetVariantIndex = float("nan")
    attempt.toolRoll = float("nan")
    attempt.approachTilt = np.asarray(
        [float("nan"), float("nan")],
        dtype=float,
    )
    attempt.orientationDeviation = float("inf")
    attempt.TWorldTCPGoal = None
    attempt.initialGuess = None
    attempt.q = None
    attempt.solutionInfo = None
    attempt.positionError = float("inf")
    attempt.orientationError = float("inf")
    attempt.poseValid = False
    attempt.limitValid = False
    attempt.stateValid = False
    attempt.stateDetail = None
    attempt.score = float("inf")
    attempt.reason = ""
    attempt.exceptionMessage = ""
    return attempt


def _normalise_state_detail(detail, default_reason):
    if detail is None:
        return ConfigNode.from_mapping({"reason": default_reason})

    if isinstance(detail, ConfigNode):
        if not hasattr(detail, "reason"):
            detail.reason = default_reason
        return detail

    if isinstance(detail, dict):
        node = ConfigNode.from_mapping(detail)
        if not hasattr(node, "reason"):
            node.reason = default_reason
        return node

    return ConfigNode.from_mapping(
        {
            "reason": default_reason,
            "detail": str(detail),
        }
    )


def evaluate_state_validity(q, options):
    """
    调用未来的碰撞/状态有效性后端。

    支持形式：
        callback(q) -> bool
        callback(q) -> (bool, detail)
        obstacle.is_state_valid(q) -> bool/(bool,detail)
        obstacle(q) -> bool/(bool,detail)
    """
    callback = options.stateValidityCallback

    if callback is None and options.obstacle is not None:
        if callable(options.obstacle):
            callback = options.obstacle
        elif hasattr(options.obstacle, "is_state_valid"):
            callback = options.obstacle.is_state_valid
        elif hasattr(options.obstacle, "state_validity_callback"):
            callback = options.obstacle.state_validity_callback
        else:
            raise ValueError(
                "options.obstacle was provided but no compatible "
                "state-validity callback exists."
            )

    if callback is None:
        return (
            True,
            ConfigNode.from_mapping({"reason": "not_checked"}),
        )

    response = callback(np.asarray(q, dtype=float).reshape(-1).copy())

    if isinstance(response, tuple) and len(response) == 2:
        valid = bool(response[0])
        detail = _normalise_state_detail(
            response[1],
            "valid" if valid else "invalid_state",
        )
        return valid, detail

    valid = bool(response)
    return (
        valid,
        ConfigNode.from_mapping(
            {"reason": "valid" if valid else "invalid_state"}
        ),
    )


def find_exact_state_cache(prior_attempts, q, tolerance):
    """对应 MATLAB findExactStateCache。"""
    q = np.asarray(q, dtype=float).reshape(-1)

    for prior in reversed(prior_attempts):
        if (
            prior.q is None
            or prior.stateDetail is None
            or not prior.poseValid
            or not prior.limitValid
        ):
            continue

        if np.max(
            np.abs(
                np.asarray(prior.q, dtype=float).reshape(-1)
                - q
            )
        ) <= float(tolerance):
            return (
                True,
                bool(prior.stateValid),
                prior.stateDetail,
            )

    return False, False, None


def append_distinct_candidate(candidates, q, tolerance):
    """
    对应 MATLAB appendDistinctCandidate。

    用包裹关节差的二范数判断旋转关节候选是否重复。
    """
    q = np.asarray(q, dtype=float).reshape(-1)

    if candidates is None or len(candidates) == 0:
        return [q.copy()], True

    for prior in candidates:
        distance = float(
            np.linalg.norm(
                wrapped_joint_difference(prior, q)
            )
        )
        if distance <= float(tolerance):
            return candidates, False

    candidates.append(q.copy())
    return candidates, True


def candidate_score(
    q,
    position_error,
    orientation_error,
    orientation_deviation,
    cfg,
    options,
):
    """对应 MATLAB candidateScore。"""
    q = np.asarray(q, dtype=float).reshape(-1)
    joint_range = (
        np.asarray(cfg.qPlanMax, dtype=float)
        - np.asarray(cfg.qPlanMin, dtype=float)
    )

    normalized_joint_difference = (
        q - options.initialGuess
    ) / joint_range
    joint_distance = float(
        np.linalg.norm(normalized_joint_difference)
    )

    pose_residual = (
        float(position_error)
        / float(options.positionTolerance)
        + float(orientation_error)
        / float(options.orientationTolerance)
    )

    normalized_from_center = (
        2.0
        * (
            q
            - (
                np.asarray(cfg.qPlanMin, dtype=float)
                + np.asarray(cfg.qPlanMax, dtype=float)
            )
            / 2.0
        )
        / joint_range
    )
    joint_limit_penalty = float(
        np.mean(np.power(normalized_from_center, 4))
    )

    return float(
        float(options.score.jointDistance) * joint_distance
        + float(options.score.jointLimit) * joint_limit_penalty
        + float(options.score.poseResidual) * pose_residual
        + float(options.score.orientationDeviation)
        * float(orientation_deviation)
    )


def _pin_reference_frame_local():
    if hasattr(pin, "ReferenceFrame"):
        return pin.ReferenceFrame.LOCAL
    return pin.LOCAL


def _log6_vector(transform):
    if hasattr(pin, "log6"):
        motion = pin.log6(transform)
    else:
        motion = pin.log(transform)
    return np.asarray(motion.vector, dtype=float).reshape(6)


def _compute_frame_jacobian_local(
    model,
    data,
    q,
    frame_id,
):
    """
    兼容 Pinocchio 2.x/3.x 的 frame Jacobian API。
    """
    local_frame = _pin_reference_frame_local()

    try:
        jacobian = pin.computeFrameJacobian(
            model,
            data,
            q,
            int(frame_id),
            local_frame,
        )
        return np.asarray(jacobian, dtype=float)
    except TypeError:
        pass

    # 旧绑定：先计算全模型 Jacobian，再提取 frame Jacobian。
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    jacobian = pin.getFrameJacobian(
        model,
        data,
        int(frame_id),
        local_frame,
    )
    return np.asarray(jacobian, dtype=float)


def _solve_damped_system(jacobian, error, damping):
    """
    v = -J^T (J J^T + lambda I)^(-1) error
    """
    task_matrix = np.dot(jacobian, jacobian.T)
    task_matrix += float(damping) * np.eye(
        task_matrix.shape[0],
        dtype=float,
    )

    try:
        dual = np.linalg.solve(task_matrix, error)
    except np.linalg.LinAlgError:
        dual = np.dot(np.linalg.pinv(task_matrix), error)

    return -np.dot(jacobian.T, dual)


def pinocchio_iterative_ik(
    cfg,
    target_world_matrix,
    initial_guess,
    matlab_weights,
    options,
    absolute_deadline,
    position_only=False,
):
    """
    使用 Pinocchio frame Jacobian + log6 的阻尼最小二乘 IK。

    返回：
        q_candidate, solution_info
    """
    robot = cfg.robot
    model = robot.model
    data = model.createData()

    q = as_vector(
        initial_guess, "initial_guess", int(model.nq)
    ).copy()

    q_min = np.asarray(cfg.qPlanMin, dtype=float).reshape(-1)
    q_max = np.asarray(cfg.qPlanMax, dtype=float).reshape(-1)
    q = np.minimum(q_max, np.maximum(q_min, q))

    frame_id = int(model.getFrameId(str(cfg.eeName)))

    # 将世界目标转换到固定 Pinocchio model/universe 坐标系。
    world_m_goal = matrix_to_se3(
        target_world_matrix,
        "target_world_matrix",
    )
    model_m_goal = (
        robot.world_M_model.inverse()
        * world_m_goal
    )

    pin_weights = matlab_pose_weights_to_pinocchio(
        matlab_weights
    )
    square_root_weights = np.sqrt(
        np.maximum(pin_weights, 0.0)
    )

    info = ConfigNode()
    info.Status = "not_started"
    info.Iterations = 0
    info.ExitFlag = 0
    info.positionError = float("inf")
    info.orientationError = float("inf")
    info.weightedErrorNorm = float("inf")
    info.stepNorm = 0.0
    info.damping = float(options.pinocchioDamping)
    info.integrationStep = float(
        options.pinocchioIntegrationStep
    )

    best_q = q.copy()
    best_measure = float("inf")
    stagnant_count = 0

    for iteration in range(int(options.maxIterations) + 1):
        if time.time() >= float(absolute_deadline):
            info.Status = "time_budget_exceeded"
            info.ExitFlag = -2
            break

        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        model_m_current = data.oMf[frame_id].copy()

        position_error = float(
            np.linalg.norm(
                np.asarray(model_m_current.translation).reshape(3)
                - np.asarray(model_m_goal.translation).reshape(3)
            )
        )
        orientation_error = rotation_angle_error(
            model_m_goal.rotation,
            model_m_current.rotation,
        )

        # current_M_goal 表示目标相对于当前 TCP 局部坐标系的位姿。
        current_m_goal = model_m_current.actInv(
            model_m_goal
        )
        error = _log6_vector(current_m_goal)
        weighted_error = square_root_weights * error

        info.Iterations = int(iteration)
        info.positionError = position_error
        info.orientationError = orientation_error
        info.weightedErrorNorm = float(
            np.linalg.norm(weighted_error)
        )

        if position_only:
            converged = (
                position_error
                <= float(options.positionTolerance)
            )
            convergence_measure = position_error
        else:
            converged = (
                position_error
                <= float(options.positionTolerance)
                and orientation_error
                <= float(options.orientationTolerance)
            )
            convergence_measure = (
                position_error
                / float(options.positionTolerance)
                + orientation_error
                / float(options.orientationTolerance)
            )

        if convergence_measure < best_measure:
            improvement = best_measure - convergence_measure
            best_measure = convergence_measure
            best_q = q.copy()

            if (
                improvement
                <= float(options.pinocchioStagnationTolerance)
            ):
                stagnant_count += 1
            else:
                stagnant_count = 0
        else:
            stagnant_count += 1

        if converged:
            info.Status = "converged"
            info.ExitFlag = 1
            return q.copy(), info

        if iteration >= int(options.maxIterations):
            info.Status = "maximum_iterations"
            info.ExitFlag = 0
            break

        if stagnant_count >= int(
            options.pinocchioStagnationIterations
        ):
            info.Status = "stagnated"
            info.ExitFlag = -1
            break

        frame_jacobian = _compute_frame_jacobian_local(
            model,
            data,
            q,
            frame_id,
        )

        try:
            jlog = np.asarray(
                pin.Jlog6(current_m_goal.inverse()),
                dtype=float,
            ).reshape(6, 6)
        except AttributeError:
            # 极旧 Pinocchio 若无 Jlog6，只能退回局部 frame Jacobian。
            # 该近似在误差较小时有效，最终仍由严格 FK 误差验收。
            jlog = np.eye(6, dtype=float)

        task_jacobian = -np.dot(jlog, frame_jacobian)

        weighted_jacobian = (
            square_root_weights.reshape(6, 1)
            * task_jacobian
        )

        velocity = _solve_damped_system(
            weighted_jacobian,
            weighted_error,
            options.pinocchioDamping,
        )

        velocity_norm = float(np.linalg.norm(velocity))
        maximum_velocity_norm = float(
            options.pinocchioMaximumVelocityNorm
        )
        if velocity_norm > maximum_velocity_norm:
            velocity *= maximum_velocity_norm / velocity_norm
            velocity_norm = maximum_velocity_norm

        info.stepNorm = velocity_norm * float(
            options.pinocchioIntegrationStep
        )

        q = np.asarray(
            pin.integrate(
                model,
                q,
                velocity
                * float(options.pinocchioIntegrationStep),
            ),
            dtype=float,
        ).reshape(-1)

        # 当前 E03 为普通 1-DoF 旋转关节，可以直接裁剪到规划合同。
        q = np.minimum(q_max, np.maximum(q_min, q))

    # 返回迭代中误差最小的配置，而不是最后一个可能已退化的配置。
    return best_q, info


def _load_analytical_solver(options):
    """
    查找可选 Python 解析 IK。

    支持：
        options.analyticalSolver = callable

    或模块：
        analyticalFunctionName.py

    模块内函数优先级：
        solve
        inverse_kinematics
        与模块末段同名的函数

    期望返回 shape=(N,nq) 或 shape=(nq,)。
    """
    if callable(options.analyticalSolver):
        return options.analyticalSolver, True, ""

    analytical_backend = str(
        getattr(options, "analyticalBackend", "python_module")
    ).strip().lower()

    if analytical_backend == "moveit_service":
        try:
            from .analytical_ik_moveit import MoveItIKFastServiceSolver
            solver = MoveItIKFastServiceSolver(
                cfg=options._cfg,
                service_name=options.analyticalMoveItService,
                planning_group=options.analyticalMoveItPlanningGroup,
                base_link=options.analyticalIKFastBaseLink,
                tip_link=options.analyticalIKFastTipLink,
                service_wait_timeout=options.analyticalServiceWaitTimeout,
                solve_timeout=options.analyticalServiceSolveTimeout,
                avoid_collisions=False,
            )
            return solver, True, ""
        except Exception as exception:
            return (
                None,
                False,
                "moveit_ikfast_service_solver_unavailable:{}".format(
                    exception
                ),
            )

    module_name = str(options.analyticalFunctionName).strip()
    if not module_name:
        return None, False, "analytical_function_name_empty"

    module = None
    import_errors = []

    for candidate_module_name in [
        module_name,
        "rrt_connect_planner." + module_name,
    ]:
        try:
            module = importlib.import_module(
                candidate_module_name
            )
            break
        except ImportError as exception:
            import_errors.append(str(exception))

    if module is None:
        return (
            None,
            False,
            "generated_analytical_ik_module_not_found:{}".format(
                " | ".join(import_errors)
            ),
        )

    function_candidates = [
        "solve",
        "inverse_kinematics",
        module_name.split(".")[-1],
    ]
    for function_name in function_candidates:
        solver = getattr(module, function_name, None)
        if callable(solver):
            return solver, True, ""

    return (
        None,
        False,
        "analytical_ik_callable_not_found_in_module",
    )


def _call_analytical_solver(
    solver,
    t_base_tcp,
    initial_guess,
    cfg,
):
    """
    兼容几种常见 Python 解析求解器签名。
    """
    try:
        return solver(
            t_base_tcp,
            initial_guess=initial_guess,
            cfg=cfg,
        )
    except TypeError:
        pass

    try:
        return solver(
            t_base_tcp,
            False,
            False,
            initial_guess,
        )
    except TypeError:
        pass

    try:
        return solver(t_base_tcp, initial_guess)
    except TypeError:
        return solver(t_base_tcp)


def make_analytical_variant_order(number_of_variants):
    """对应 MATLAB makeAnalyticalVariantOrder。"""
    number_of_variants = int(number_of_variants)
    if number_of_variants <= 1:
        return list(range(number_of_variants))

    coverage_count = min(number_of_variants - 1, 31)
    coverage_float = np.linspace(
        1,
        number_of_variants - 1,
        coverage_count,
    )
    coverage = [
        int(round(value))
        for value in coverage_float
    ]

    order = []
    for index in [0] + coverage + list(
        range(1, number_of_variants)
    ):
        if index not in order:
            order.append(index)
    return order


def normalize_analytical_configuration(
    q_raw,
    q_reference,
    q_minimum,
    q_maximum,
):
    """
    将解析解按 2*pi 等价关系映射到规划范围内，并选择最接近参考解者。
    """
    q_raw = np.asarray(q_raw, dtype=float).reshape(-1)
    q_reference = np.asarray(
        q_reference, dtype=float
    ).reshape(-1)
    q_minimum = np.asarray(
        q_minimum, dtype=float
    ).reshape(-1)
    q_maximum = np.asarray(
        q_maximum, dtype=float
    ).reshape(-1)

    if not (
        q_raw.size == q_reference.size
        == q_minimum.size
        == q_maximum.size
    ):
        return np.full(q_raw.shape, np.nan), False

    if not np.all(np.isfinite(q_raw)):
        return np.full(q_raw.shape, np.nan), False

    q = np.full(q_raw.shape, np.nan, dtype=float)

    for joint_index in range(q_raw.size):
        minimum_turn = int(
            math.ceil(
                (
                    q_minimum[joint_index]
                    - q_raw[joint_index]
                )
                / (2.0 * math.pi)
            )
        )
        maximum_turn = int(
            math.floor(
                (
                    q_maximum[joint_index]
                    - q_raw[joint_index]
                )
                / (2.0 * math.pi)
            )
        )

        if minimum_turn > maximum_turn:
            return q, False

        turns = np.arange(
            minimum_turn,
            maximum_turn + 1,
            dtype=float,
        )
        equivalents = (
            q_raw[joint_index]
            + 2.0 * math.pi * turns
        )
        best_index = int(
            np.argmin(
                np.abs(
                    equivalents
                    - q_reference[joint_index]
                )
            )
        )
        q[joint_index] = equivalents[best_index]

    return q, True


def solve_analytical_candidates(
    cfg,
    target_transforms,
    roll_candidates,
    tilt_pairs,
    requested_transform,
    options,
    start_time,
):
    """
    对应 MATLAB solveAnalyticalCandidates。

    若 Python 解析 IK 模块不存在，只返回 report.available=False，
    主流程自动继续 Pinocchio 数值 IK。
    """
    attempts = []
    report = ConfigNode.from_mapping(
        {
            "available": False,
            "used": False,
            "variantsTried": 0,
            "enumerationComplete": False,
            "exactCollisionCacheHits": 0,
            "failureMessage": "",
        }
    )

    if not options.useAnalyticalIK:
        report.failureMessage = "analytical_ik_disabled"
        return attempts, report

    solver, available, message = _load_analytical_solver(
        options
    )
    report.available = bool(available)
    if not available:
        report.failureMessage = message
        return attempts, report

    maximum_analytical_time = min(
        float(options.analyticalTimeFraction)
        * float(options.maxSolveTime),
        float(options.maxSolveTime)
        - float(options.numericReserveTime),
    )

    if maximum_analytical_time <= 0.0:
        report.failureMessage = (
            "no_time_reserved_for_analytical_ik"
        )
        return attempts, report

    analytical_deadline = (
        float(start_time) + maximum_analytical_time
    )
    number_of_variants = min(
        len(target_transforms),
        int(options.analyticalMaximumTargetVariants),
    )
    variant_order = make_analytical_variant_order(
        number_of_variants
    )
    distinct_valid_candidates = []
    requested_position = np.asarray(
        requested_transform[0:3, 3],
        dtype=float,
    ).reshape(3)

    deadline_reached = False
    goal_portfolio_full = False

    world_m_base = matrix_to_se3(
        cfg.frames.TWorldBase,
        "cfg.frames.TWorldBase",
    )

    for order_index, target_index in enumerate(variant_order):
        if time.time() >= analytical_deadline:
            deadline_reached = True
            break

        current_target = target_transforms[target_index]
        world_m_tcp = matrix_to_se3(
            current_target, "analytical target"
        )
        base_m_tcp = world_m_base.inverse() * world_m_tcp
        t_base_tcp = se3_to_matrix(base_m_tcp)

        try:
            configurations = _call_analytical_solver(
                solver,
                t_base_tcp,
                options.initialGuess,
                cfg,
            )
            report.used = True
        except Exception as exception:
            report.failureMessage = (
                "analytical_ik_call_failed:{}".format(
                    str(exception)
                )
            )
            return attempts, report

        report.variantsTried = order_index + 1

        if configurations is None:
            continue

        configurations = np.asarray(
            configurations, dtype=float
        )
        if configurations.size == 0:
            continue

        if configurations.ndim == 1:
            configurations = configurations.reshape(1, -1)

        if (
            configurations.ndim != 2
            or configurations.shape[1] != int(cfg.nq)
        ):
            report.failureMessage = (
                "analytical_ik_returned_invalid_dimension"
            )
            return attempts, report

        configurations = configurations[
            0:int(
                options.analyticalMaximumSolutionsPerVariant
            ),
            :,
        ]

        for configuration in configurations:
            if time.time() >= analytical_deadline:
                deadline_reached = True
                break

            attempt = empty_attempt()
            attempt.source = "analytical"
            attempt.seedIndex = 0
            attempt.targetVariantIndex = target_index + 1
            attempt.toolRoll = float(
                roll_candidates[target_index]
            )
            attempt.approachTilt = np.asarray(
                tilt_pairs[target_index], dtype=float
            ).copy()
            attempt.TWorldTCPGoal = current_target.copy()
            attempt.orientationDeviation = (
                rotation_angle_error(
                    requested_transform[0:3, 0:3],
                    current_target[0:3, 0:3],
                )
            )
            attempt.solutionInfo = ConfigNode.from_mapping(
                {
                    "Status": "analytical_closed_form",
                    "Iterations": 0,
                    "ExitFlag": 1,
                }
            )

            q_candidate, within_limits = (
                normalize_analytical_configuration(
                    configuration,
                    options.initialGuess,
                    cfg.qPlanMin,
                    cfg.qPlanMax,
                )
            )
            attempt.q = q_candidate

            if (
                not within_limits
                or not np.all(np.isfinite(q_candidate))
            ):
                attempt.reason = (
                    "analytical_solution_outside_planning_limits"
                )
                attempts.append(attempt)
                continue

            fk_candidate = e03_fk(cfg, q_candidate)
            position_error = float(
                np.linalg.norm(
                    fk_candidate.positionWorld
                    - requested_position
                )
            )
            orientation_error = rotation_angle_error(
                current_target[0:3, 0:3],
                fk_candidate.TWorldTCP[0:3, 0:3],
            )

            attempt.positionError = position_error
            attempt.orientationError = orientation_error
            attempt.poseValid = bool(
                position_error
                <= float(options.positionTolerance)
                and orientation_error
                <= float(options.orientationTolerance)
            )
            attempt.limitValid = bool(
                attempt.poseValid
                and np.all(
                    q_candidate
                    >= np.asarray(cfg.qPlanMin)
                    - float(options.jointTolerance)
                )
                and np.all(
                    q_candidate
                    <= np.asarray(cfg.qPlanMax)
                    + float(options.jointTolerance)
                )
            )

            if not attempt.poseValid:
                attempt.reason = (
                    "analytical_pose_tolerance_not_satisfied"
                )
                attempts.append(attempt)
                continue

            if not attempt.limitValid:
                attempt.reason = (
                    "analytical_planning_joint_limit_violation"
                )
                attempts.append(attempt)
                continue

            cache_hit, state_valid, state_detail = (
                find_exact_state_cache(
                    attempts,
                    q_candidate,
                    options.exactDuplicateTolerance,
                )
            )
            if cache_hit:
                report.exactCollisionCacheHits += 1
            else:
                state_valid, state_detail = (
                    evaluate_state_validity(
                        q_candidate, options
                    )
                )

            attempt.stateValid = bool(state_valid)
            attempt.stateDetail = state_detail

            if not state_valid:
                attempt.reason = "invalid_state:{}".format(
                    str(state_detail.reason)
                )
                attempts.append(attempt)
                continue

            attempt.reason = "valid"
            attempt.score = candidate_score(
                q_candidate,
                position_error,
                orientation_error,
                attempt.orientationDeviation,
                cfg,
                options,
            )
            attempts.append(attempt)

            distinct_valid_candidates, _ = (
                append_distinct_candidate(
                    distinct_valid_candidates,
                    q_candidate,
                    options.deduplicationTolerance,
                )
            )
            if len(distinct_valid_candidates) >= int(
                options.maxGoalCandidates
            ):
                goal_portfolio_full = True
                break

        if deadline_reached or goal_portfolio_full:
            break

    report.enumerationComplete = bool(
        not deadline_reached
        and report.variantsTried == number_of_variants
    )

    if not report.failureMessage:
        if report.enumerationComplete:
            report.failureMessage = (
                "analytical_enumeration_complete"
            )
        elif deadline_reached:
            report.failureMessage = (
                "analytical_time_slice_exhausted"
            )
        elif goal_portfolio_full:
            report.failureMessage = (
                "analytical_goal_portfolio_full"
            )
        else:
            report.failureMessage = (
                "analytical_enumeration_stopped"
            )

    return attempts, report


def select_distinct_goal_candidates(
    attempts,
    cfg,
    options,
):
    """对应 MATLAB selectDistinctGoalCandidates。"""
    valid_indices = []
    for index, attempt in enumerate(attempts):
        if (
            attempt.poseValid
            and attempt.limitValid
            and attempt.stateValid
            and attempt.q is not None
        ):
            valid_indices.append(index)

    valid_indices.sort(
        key=lambda index: float(attempts[index].score)
    )

    selected_indices = []
    selected_scores = []
    selected_configurations = []

    for attempt_index in valid_indices:
        q = np.asarray(
            attempts[attempt_index].q, dtype=float
        ).reshape(-1)

        is_distinct = True
        for prior in selected_configurations:
            maximum_joint_difference = float(
                np.max(np.abs(prior - q))
            )
            if maximum_joint_difference <= float(
                options.deduplicationTolerance
            ):
                is_distinct = False
                break

        if not is_distinct:
            continue

        selected_indices.append(attempt_index)
        selected_scores.append(
            float(attempts[attempt_index].score)
        )
        selected_configurations.append(q.copy())

        if len(selected_indices) >= int(
            options.maxGoalCandidates
        ):
            break

    return selected_indices, selected_scores


def classify_failure(
    attempts,
    pose_valid_count,
    limit_valid_count,
    collision_free_count,
):
    """对应 MATLAB classifyFailure。"""
    if len(attempts) == 0:
        return "ik_no_attempt_completed"

    if all(
        attempt.reason == "ik_solver_exception"
        for attempt in attempts
    ):
        return "ik_solver_exception"

    if int(pose_valid_count) == 0:
        return "ik_no_pose_solution"

    if int(limit_valid_count) == 0:
        return "ik_solution_outside_planning_limits"

    if int(collision_free_count) == 0:
        invalid_reasons = sorted(
            set(
                attempt.reason
                for attempt in attempts
                if str(attempt.reason).startswith(
                    "invalid_state:"
                )
            )
        )
        if not invalid_reasons:
            return "ik_solution_not_state_valid"
        return (
            "ik_solution_in_collision_or_clearance:"
            + ",".join(invalid_reasons)
        )

    return "ik_no_acceptable_solution"


def _initial_result(cfg, requested, target_transforms):
    result = ConfigNode()
    result.success = False
    result.reason = ""
    result.q = np.full(int(cfg.nq), np.nan, dtype=float)

    result.TWorldTCPGoal = requested.copy()
    result.requestedTWorldTCPGoal = requested.copy()
    result.selectedTWorldTCPGoal = np.full(
        (4, 4), np.nan, dtype=float
    )
    result.selectedTargetRPYWorld = np.full(
        3, np.nan, dtype=float
    )
    result.selectedApproachTilt = np.full(
        2, np.nan, dtype=float
    )
    result.selectedToolRoll = float("nan")
    result.selectedOrientationDeviation = float("inf")

    result.targetPositionWorld = requested[0:3, 3].copy()
    result.targetRPYWorld = rotation_to_rpy(
        requested[0:3, 0:3]
    )

    result.actualTWorldTCP = np.full(
        (4, 4), np.nan, dtype=float
    )
    result.actualPositionWorld = np.full(
        3, np.nan, dtype=float
    )
    result.positionError = float("inf")
    result.orientationError = float("inf")
    result.stateValid = False
    result.stateDetail = None

    result.attempts = []
    result.goalCandidates = np.zeros(
        (0, int(cfg.nq)), dtype=float
    )
    result.goalCandidateAttemptIndices = np.zeros(
        0, dtype=int
    )
    result.goalCandidateTransforms = np.zeros(
        (4, 4, 0), dtype=float
    )
    result.goalCandidateScores = np.zeros(
        0, dtype=float
    )

    result.elapsedTime = 0.0
    result.timedOut = False
    result.attemptedSeeds = 0
    result.attemptedPairs = 0
    result.numberOfTargetVariants = len(target_transforms)

    result.targetVariantPoseValidCount = np.zeros(
        len(target_transforms), dtype=int
    )
    result.targetVariantLimitValidCount = np.zeros(
        len(target_transforms), dtype=int
    )
    result.targetVariantCollisionFreeCount = np.zeros(
        len(target_transforms), dtype=int
    )

    result.failureClassAtDeadline = ""
    result.analyticalIKAvailable = False
    result.analyticalIKUsed = False
    result.analyticalVariantsTried = 0
    result.analyticalCandidatesTried = 0
    result.analyticalCollisionFreeCount = 0
    result.analyticalEnumerationComplete = False
    result.analyticalFailureMessage = ""
    result.numericAttemptedPairs = 0
    result.exactCollisionCacheHits = 0
    result.positionOnlyFallbackUsed = False
    result.positionOnlyAttempts = 0
    result.positionOnlyCollisionFreeCount = 0
    result.bestAttemptIndex = float("nan")
    result.solutionInfo = None
    return result


def _update_attempt_counters(result, attempt):
    target_index = int(attempt.targetVariantIndex) - 1
    if target_index < 0 or target_index >= int(
        result.numberOfTargetVariants
    ):
        return

    if attempt.poseValid:
        result.targetVariantPoseValidCount[
            target_index
        ] += 1

    if attempt.poseValid and attempt.limitValid:
        result.targetVariantLimitValidCount[
            target_index
        ] += 1

    if attempt.stateValid:
        result.targetVariantCollisionFreeCount[
            target_index
        ] += 1


def e03_ik(cfg, target_world, options=None):
    """
    E03 世界坐标目标逆运动学。

    返回：
        q_solution:
            shape=(nq,)。失败时为 NaN。
        result:
            ConfigNode，字段与 MATLAB au_i5_ik 结果尽量一一对应。
    """
    if not hasattr(cfg, "robot") or cfg.robot is None:
        raise ValueError(
            "cfg.robot is not loaded. Call "
            "e03_config(load_robot_model=True)."
        )

    options = apply_defaults(cfg, options)
    requested = resolve_target_transform(
        cfg, target_world, options
    )
    (
        target_transforms,
        tool_roll_candidates,
        approach_tilt_pairs,
    ) = create_target_transforms(requested, options)

    q_solution = np.full(
        int(cfg.nq), np.nan, dtype=float
    )
    result = _initial_result(
        cfg, requested, target_transforms
    )

    start_time = time.time()
    absolute_deadline = (
        start_time + float(options.maxSolveTime)
    )

    seed_configurations = create_seeds(cfg, options)
    number_of_seeds = seed_configurations.shape[0]
    schedule = create_attempt_schedule(
        number_of_seeds,
        len(target_transforms),
        options,
    )

    attempts = []
    online_distinct_candidates = []
    pose_valid_count = 0
    limit_valid_count = 0
    collision_free_count = 0

    analytical_attempts, analytical_report = (
        solve_analytical_candidates(
            cfg,
            target_transforms,
            tool_roll_candidates,
            approach_tilt_pairs,
            requested,
            options,
            start_time,
        )
    )

    result.analyticalIKAvailable = bool(
        analytical_report.available
    )
    result.analyticalIKUsed = bool(
        analytical_report.used
    )
    result.analyticalVariantsTried = int(
        analytical_report.variantsTried
    )
    result.analyticalCandidatesTried = len(
        analytical_attempts
    )
    result.analyticalEnumerationComplete = bool(
        analytical_report.enumerationComplete
    )
    result.analyticalFailureMessage = str(
        analytical_report.failureMessage
    )
    result.exactCollisionCacheHits = int(
        analytical_report.exactCollisionCacheHits
    )

    for analytical_attempt in analytical_attempts:
        analytical_attempt.attemptIndex = len(attempts) + 1
        attempts.append(analytical_attempt)
        _update_attempt_counters(
            result, analytical_attempt
        )

        if analytical_attempt.poseValid:
            pose_valid_count += 1
        if (
            analytical_attempt.poseValid
            and analytical_attempt.limitValid
        ):
            limit_valid_count += 1
        if analytical_attempt.stateValid:
            collision_free_count += 1
            result.analyticalCollisionFreeCount += 1
            online_distinct_candidates, _ = (
                append_distinct_candidate(
                    online_distinct_candidates,
                    analytical_attempt.q,
                    options.deduplicationTolerance,
                )
            )

    # 数值 IK：每个 seed-target pair 共用绝对截止时间。
    for schedule_index, pair in enumerate(schedule):
        reserve_position_only = bool(
            options.allowPositionOnlyFallback
            and (
                options.alwaysAugmentPositionOnly
                or len(online_distinct_candidates) == 0
            )
        )
        active_numeric_deadline = absolute_deadline
        if reserve_position_only:
            active_numeric_deadline = max(
                start_time,
                absolute_deadline
                - float(options.positionOnlyReserveTime),
            )

        if time.time() >= active_numeric_deadline:
            result.timedOut = True
            break

        if len(online_distinct_candidates) >= int(
            options.maxGoalCandidates
        ):
            break

        seed_index = int(pair[0])
        target_index = int(pair[1])
        current_target = target_transforms[target_index]

        attempt = empty_attempt()
        attempt.attemptIndex = len(attempts) + 1
        attempt.seedIndex = seed_index + 1
        attempt.targetVariantIndex = target_index + 1
        attempt.source = "numerical"
        attempt.toolRoll = float(
            tool_roll_candidates[target_index]
        )
        attempt.approachTilt = np.asarray(
            approach_tilt_pairs[target_index],
            dtype=float,
        ).copy()
        attempt.TWorldTCPGoal = current_target.copy()
        attempt.orientationDeviation = rotation_angle_error(
            requested[0:3, 0:3],
            current_target[0:3, 0:3],
        )
        attempt.initialGuess = seed_configurations[
            seed_index, :
        ].copy()
        result.numericAttemptedPairs = schedule_index + 1

        try:
            q_candidate, solution_info = (
                pinocchio_iterative_ik(
                    cfg,
                    current_target,
                    attempt.initialGuess,
                    options.weights,
                    options,
                    active_numeric_deadline,
                    position_only=False,
                )
            )
        except Exception as exception:
            attempt.reason = "ik_solver_exception"
            attempt.exceptionMessage = str(exception)
            attempts.append(attempt)
            continue

        attempt.q = np.asarray(
            q_candidate, dtype=float
        ).reshape(-1)
        attempt.solutionInfo = solution_info

        fk_candidate = e03_fk(cfg, attempt.q)
        position_error = float(
            np.linalg.norm(
                fk_candidate.positionWorld
                - result.targetPositionWorld
            )
        )
        orientation_error = rotation_angle_error(
            current_target[0:3, 0:3],
            fk_candidate.TWorldTCP[0:3, 0:3],
        )

        attempt.positionError = position_error
        attempt.orientationError = orientation_error
        attempt.poseValid = bool(
            position_error
            <= float(options.positionTolerance)
            and orientation_error
            <= float(options.orientationTolerance)
        )

        attempt.limitValid = bool(
            np.all(
                attempt.q
                >= np.asarray(cfg.qPlanMin)
                - float(options.jointTolerance)
            )
            and np.all(
                attempt.q
                <= np.asarray(cfg.qPlanMax)
                + float(options.jointTolerance)
            )
        )

        if attempt.poseValid:
            pose_valid_count += 1
            result.targetVariantPoseValidCount[
                target_index
            ] += 1

        if not attempt.poseValid:
            attempt.reason = (
                "pose_tolerance_not_satisfied"
            )
            attempts.append(attempt)
            continue

        if not attempt.limitValid:
            attempt.reason = (
                "planning_joint_limit_violation"
            )
            attempts.append(attempt)
            continue

        limit_valid_count += 1
        result.targetVariantLimitValidCount[
            target_index
        ] += 1

        cache_hit, state_valid, state_detail = (
            find_exact_state_cache(
                attempts,
                attempt.q,
                options.exactDuplicateTolerance,
            )
        )
        if cache_hit:
            result.exactCollisionCacheHits += 1
        else:
            state_valid, state_detail = (
                evaluate_state_validity(
                    attempt.q, options
                )
            )

        attempt.stateValid = bool(state_valid)
        attempt.stateDetail = state_detail

        if not state_valid:
            attempt.reason = "invalid_state:{}".format(
                str(state_detail.reason)
            )
            attempts.append(attempt)
            continue

        collision_free_count += 1
        result.targetVariantCollisionFreeCount[
            target_index
        ] += 1

        attempt.reason = "valid"
        attempt.score = candidate_score(
            attempt.q,
            position_error,
            orientation_error,
            attempt.orientationDeviation,
            cfg,
            options,
        )
        attempts.append(attempt)

        online_distinct_candidates, _ = (
            append_distinct_candidate(
                online_distinct_candidates,
                attempt.q,
                options.deduplicationTolerance,
            )
        )

        if (
            options.returnFirstValid
            or len(online_distinct_candidates)
            >= int(options.maxGoalCandidates)
        ):
            break

    # 位置优先回退：只约束 TCP 位置，最后把实际 FK 姿态作为该候选目标。
    if (
        (
            len(online_distinct_candidates) == 0
            or options.alwaysAugmentPositionOnly
        )
        and options.allowPositionOnlyFallback
    ):
        exact_count = min(
            number_of_seeds,
            int(options.exactPoseSeedCount),
        )
        evenly_spaced = np.round(
            np.linspace(
                0,
                number_of_seeds - 1,
                exact_count,
            )
        ).astype(int)
        seed_order = []
        for seed_index in list(
            range(exact_count)
        ) + evenly_spaced.tolist():
            if int(seed_index) not in seed_order:
                seed_order.append(int(seed_index))

        for seed_index in seed_order:
            if (
                time.time() >= absolute_deadline
                or len(online_distinct_candidates)
                >= int(options.maxGoalCandidates)
            ):
                break

            result.positionOnlyFallbackUsed = True
            result.positionOnlyAttempts += 1

            attempt = empty_attempt()
            attempt.attemptIndex = len(attempts) + 1
            attempt.seedIndex = seed_index + 1
            attempt.targetVariantIndex = 1
            attempt.source = "numerical_position_only"
            attempt.initialGuess = seed_configurations[
                seed_index, :
            ].copy()

            try:
                q_candidate, solution_info = (
                    pinocchio_iterative_ik(
                        cfg,
                        requested,
                        attempt.initialGuess,
                        options.positionOnlyWeights,
                        options,
                        absolute_deadline,
                        position_only=True,
                    )
                )
            except Exception as exception:
                attempt.reason = (
                    "position_only_solver_exception"
                )
                attempt.exceptionMessage = str(exception)
                attempts.append(attempt)
                continue

            attempt.q = np.asarray(
                q_candidate, dtype=float
            ).reshape(-1)
            attempt.solutionInfo = solution_info
            fk_candidate = e03_fk(cfg, attempt.q)

            position_error = float(
                np.linalg.norm(
                    fk_candidate.positionWorld
                    - result.targetPositionWorld
                )
            )
            orientation_deviation = rotation_angle_error(
                requested[0:3, 0:3],
                fk_candidate.TWorldTCP[0:3, 0:3],
            )

            attempt.positionError = position_error
            attempt.orientationError = 0.0
            attempt.orientationDeviation = (
                orientation_deviation
            )
            attempt.TWorldTCPGoal = (
                fk_candidate.TWorldTCP.copy()
            )
            attempt.toolRoll = float("nan")
            attempt.approachTilt = np.full(
                2, np.nan, dtype=float
            )
            attempt.poseValid = bool(
                position_error
                <= float(options.positionTolerance)
            )
            attempt.limitValid = bool(
                np.all(
                    attempt.q
                    >= np.asarray(cfg.qPlanMin)
                    - float(options.jointTolerance)
                )
                and np.all(
                    attempt.q
                    <= np.asarray(cfg.qPlanMax)
                    + float(options.jointTolerance)
                )
            )

            if not attempt.poseValid:
                attempt.reason = (
                    "position_tolerance_not_satisfied"
                )
                attempts.append(attempt)
                continue

            pose_valid_count += 1

            if not attempt.limitValid:
                attempt.reason = (
                    "planning_joint_limit_violation"
                )
                attempts.append(attempt)
                continue

            limit_valid_count += 1
            state_valid, state_detail = (
                evaluate_state_validity(
                    attempt.q, options
                )
            )
            attempt.stateValid = bool(state_valid)
            attempt.stateDetail = state_detail

            if not state_valid:
                attempt.reason = "invalid_state:{}".format(
                    str(state_detail.reason)
                )
                attempts.append(attempt)
                continue

            collision_free_count += 1
            result.positionOnlyCollisionFreeCount += 1
            attempt.reason = "valid"
            attempt.score = candidate_score(
                attempt.q,
                position_error,
                0.0,
                orientation_deviation,
                cfg,
                options,
            )
            attempts.append(attempt)

            online_distinct_candidates, _ = (
                append_distinct_candidate(
                    online_distinct_candidates,
                    attempt.q,
                    options.deduplicationTolerance,
                )
            )

    result.attempts = attempts
    result.numberOfSeeds = int(number_of_seeds)
    result.numberOfAttempts = int(
        len(schedule)
        + int(options.analyticalMaximumTargetVariants)
        * int(
            options.analyticalMaximumSolutionsPerVariant
        )
    )
    result.attemptedPairs = len(attempts)
    result.poseValidCount = int(pose_valid_count)
    result.limitValidCount = int(limit_valid_count)
    result.collisionFreeCount = int(
        collision_free_count
    )
    result.elapsedTime = float(time.time() - start_time)

    attempted_seed_indices = set()
    for attempt in attempts:
        if (
            attempt.source == "numerical"
            and np.isfinite(float(attempt.seedIndex))
        ):
            attempted_seed_indices.add(
                int(attempt.seedIndex)
            )
    result.attemptedSeeds = len(
        attempted_seed_indices
    )

    selected_indices, selected_scores = (
        select_distinct_goal_candidates(
            attempts, cfg, options
        )
    )

    result.goalCandidateAttemptIndices = np.asarray(
        [index + 1 for index in selected_indices],
        dtype=int,
    )
    result.goalCandidateScores = np.asarray(
        selected_scores, dtype=float
    )

    if selected_indices:
        result.goalCandidates = np.vstack(
            [
                np.asarray(
                    attempts[index].q,
                    dtype=float,
                ).reshape(1, -1)
                for index in selected_indices
            ]
        )

        result.goalCandidateTransforms = np.stack(
            [
                np.asarray(
                    attempts[index].TWorldTCPGoal,
                    dtype=float,
                ).reshape(4, 4)
                for index in selected_indices
            ],
            axis=2,
        )
    else:
        result.goalCandidates = np.zeros(
            (0, int(cfg.nq)), dtype=float
        )
        result.goalCandidateTransforms = np.zeros(
            (4, 4, 0), dtype=float
        )

    result.uniqueCollisionFreeCount = int(
        result.goalCandidates.shape[0]
    )

    if not selected_indices:
        result.failureClassAtDeadline = classify_failure(
            attempts,
            pose_valid_count,
            limit_valid_count,
            collision_free_count,
        )

        if (
            result.analyticalEnumerationComplete
            and result.analyticalIKUsed
            and pose_valid_count > 0
            and collision_free_count == 0
        ):
            result.reason = (
                "ik_all_enumerated_analytical_branches_in_collision:"
                + result.failureClassAtDeadline
            )
        elif result.timedOut:
            result.reason = (
                "ik_time_budget_exceeded:"
                + result.failureClassAtDeadline
            )
        else:
            result.reason = (
                result.failureClassAtDeadline
            )
        return q_solution, result

    best_index = selected_indices[0]
    best_attempt = attempts[best_index]
    best_candidate = np.asarray(
        best_attempt.q, dtype=float
    ).reshape(-1)
    best_fk = e03_fk(cfg, best_candidate)

    q_solution = best_candidate.copy()
    result.success = True
    result.reason = "success"
    result.timedOut = False
    result.q = best_candidate.copy()
    result.bestAttemptIndex = best_index + 1

    result.selectedTWorldTCPGoal = np.asarray(
        best_attempt.TWorldTCPGoal,
        dtype=float,
    ).reshape(4, 4).copy()
    result.selectedTargetRPYWorld = rotation_to_rpy(
        result.selectedTWorldTCPGoal[0:3, 0:3]
    )
    result.selectedApproachTilt = np.asarray(
        best_attempt.approachTilt,
        dtype=float,
    ).reshape(2).copy()
    result.selectedToolRoll = float(
        best_attempt.toolRoll
    )
    result.selectedOrientationDeviation = float(
        best_attempt.orientationDeviation
    )

    result.actualTWorldTCP = (
        best_fk.TWorldTCP.copy()
    )
    result.actualPositionWorld = (
        best_fk.positionWorld.copy()
    )
    result.positionError = float(
        best_attempt.positionError
    )
    result.orientationError = float(
        best_attempt.orientationError
    )
    result.stateValid = bool(
        best_attempt.stateValid
    )
    result.stateDetail = best_attempt.stateDetail
    result.solutionInfo = best_attempt.solutionInfo
    return q_solution, result


def au_i5_ik(cfg, target_world, options=None):
    """兼容原 MATLAB 函数名。"""
    return e03_ik(cfg, target_world, options)
