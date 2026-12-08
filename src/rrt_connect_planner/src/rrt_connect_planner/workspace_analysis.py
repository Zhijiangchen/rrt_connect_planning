#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
世界坐标契约检查与采摘区域先验评估。

对应 MATLAB：
    validate_world_frame_contract.m
    assess_harvest_workspace_prior.m
        └── suggestBasePlacement(...)

Pinocchio 坐标说明：

MATLAB 通过替换 fixed base joint，使 rigidBodyTree.BaseName 直接成为 world。
Pinocchio 固定基座模型内部根通常叫 universe，并通过外部固定变换保存：

    world_M_frame =
        world_M_model * model_M_frame

因此 Python 不比较字符串 `robot.BaseName == worldName`，而是严格检查：

    1. cfg.worldName 与 cfg.frames.worldName 一致；
    2. robot.world_M_model 与 cfg.frames.worldMModel 一致；
    3. FK 计算的 world_M_base 与 cfg.frames.worldMBase 一致；
    4. world_M_tcp = world_M_base * base_M_tcp；
    5. 环境对象数量、名称和 world 位姿元数据一致。
"""

from __future__ import absolute_import, division, print_function

import copy
import math

import numpy as np

from .config_node import ConfigNode
from .planner_dependencies import resolve_callable


def _rotation_matrix_from_rpy(rpy):
    """R = Rz(yaw) Ry(pitch) Rx(roll)。"""
    rpy = np.asarray(rpy, dtype=float).reshape(-1)

    if (
        rpy.size != 3
        or not np.all(np.isfinite(rpy))
    ):
        raise ValueError(
            "rpy must be finite [roll,pitch,yaw]."
        )

    roll, pitch, yaw = [
        float(value) for value in rpy
    ]

    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    rotation_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ],
        dtype=float,
    )
    rotation_y = np.asarray(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ],
        dtype=float,
    )
    rotation_z = np.asarray(
        [
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    return np.dot(
        rotation_z,
        np.dot(rotation_y, rotation_x),
    )


def _pose_matrix(xyz, rpy):
    xyz = np.asarray(xyz, dtype=float).reshape(-1)

    if (
        xyz.size != 3
        or not np.all(np.isfinite(xyz))
    ):
        raise ValueError(
            "xyz must contain three finite values."
        )

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = _rotation_matrix_from_rpy(
        rpy
    )
    transform[:3, 3] = xyz
    return transform


def _normalise_q(cfg, q_test):
    if q_test is None:
        q_test = cfg.qHome

    q_test = np.asarray(
        q_test,
        dtype=float,
    ).reshape(-1)

    if (
        q_test.size != int(cfg.nq)
        or not np.all(np.isfinite(q_test))
    ):
        raise ValueError(
            "q_test must contain cfg.nq finite joint values."
        )

    return q_test


def _combined_environment_metadata(obstacle):
    metadata = []

    if (
        hasattr(obstacle, "fixed")
        and hasattr(obstacle.fixed, "metadata")
    ):
        metadata.extend(
            list(obstacle.fixed.metadata)
        )

    if (
        hasattr(obstacle, "dynamic")
        and bool(
            getattr(
                obstacle.dynamic,
                "active",
                False,
            )
        )
        and hasattr(obstacle.dynamic, "metadata")
    ):
        metadata.extend(
            list(obstacle.dynamic.metadata)
        )

    return metadata


def _environment_world_matrix(environment_object):
    if hasattr(
        environment_object,
        "TWorldObject",
    ):
        return np.asarray(
            environment_object.TWorldObject,
            dtype=float,
        ).reshape(4, 4)

    if hasattr(
        environment_object,
        "worldPlacement",
    ):
        placement = environment_object.worldPlacement
        transform = np.eye(4, dtype=float)
        transform[:3, :3] = np.asarray(
            placement.rotation,
            dtype=float,
        ).reshape(3, 3)
        transform[:3, 3] = np.asarray(
            placement.translation,
            dtype=float,
        ).reshape(3)
        return transform

    raise ValueError(
        "Environment object has no world pose field."
    )


def validate_world_frame_contract(
    cfg,
    obstacle,
    q_test=None,
    fk_callback=None,
    print_summary=True,
):
    """
    检查 world/base/TCP/障碍物坐标一致性。

    fk_callback 仅供单元测试或自定义 FK。默认使用 e03_fk。
    """
    q_test = _normalise_q(cfg, q_test)

    if str(cfg.worldName) != str(
        cfg.frames.worldName
    ):
        raise ValueError(
            "cfg.worldName and cfg.frames.worldName do not match."
        )

    if cfg.robot is None:
        raise ValueError(
            "cfg.robot is not loaded."
        )

    expected_world_model = np.asarray(
        cfg.frames.TWorldModel,
        dtype=float,
    ).reshape(4, 4)

    actual_world_model = np.eye(4, dtype=float)
    actual_world_model[:3, :3] = np.asarray(
        cfg.robot.world_M_model.rotation,
        dtype=float,
    ).reshape(3, 3)
    actual_world_model[:3, 3] = np.asarray(
        cfg.robot.world_M_model.translation,
        dtype=float,
    ).reshape(3)

    world_model_error = float(
        np.linalg.norm(
            actual_world_model
            - expected_world_model,
            ord="fro",
        )
    )

    if world_model_error > 1.0e-9:
        raise RuntimeError(
            "robot.world_M_model differs from "
            "cfg.frames.TWorldModel."
        )

    if fk_callback is None:
        from .forward_kinematics import e03_fk
        fk_callback = e03_fk

    fk = fk_callback(cfg, q_test)

    base_transform_error = float(
        np.linalg.norm(
            np.asarray(
                fk.TWorldBase,
                dtype=float,
            )
            - np.asarray(
                cfg.frames.TWorldBase,
                dtype=float,
            ),
            ord="fro",
        )
    )

    if base_transform_error > 1.0e-9:
        raise RuntimeError(
            "FK world->base differs from cfg.frames.TWorldBase."
        )

    metadata = _combined_environment_metadata(
        obstacle
    )

    if len(obstacle.env) != len(metadata):
        raise RuntimeError(
            "obstacle.env has {} objects, but metadata has {}.".format(
                len(obstacle.env),
                len(metadata),
            )
        )

    environment_names = []
    environment_positions_world = np.zeros(
        (len(obstacle.env), 3),
        dtype=float,
    )
    environment_pose_errors = np.zeros(
        len(obstacle.env),
        dtype=float,
    )

    for index, environment_object in enumerate(
        obstacle.env
    ):
        metadata_item = metadata[index]
        object_name = str(
            environment_object.name
        )
        metadata_name = str(
            metadata_item.name
        )

        if object_name != metadata_name:
            raise RuntimeError(
                "Environment object/metadata name mismatch at "
                "index {}: '{}' vs '{}'.".format(
                    index,
                    object_name,
                    metadata_name,
                )
            )

        object_transform = (
            _environment_world_matrix(
                environment_object
            )
        )

        metadata_transform = np.asarray(
            metadata_item.TWorldObject,
            dtype=float,
        ).reshape(4, 4)

        environment_pose_errors[index] = (
            np.linalg.norm(
                object_transform
                - metadata_transform,
                ord="fro",
            )
        )

        if environment_pose_errors[index] > 1.0e-9:
            raise RuntimeError(
                "Environment object '{}' world pose differs "
                "from metadata.".format(object_name)
            )

        environment_names.append(object_name)
        environment_positions_world[index, :] = (
            object_transform[:3, 3]
        )

    report = ConfigNode()
    report.valid = True
    report.worldName = str(cfg.worldName)

    # 逻辑 ROS 根是 world；Pinocchio 内部根另行报告。
    report.robotRootName = str(cfg.worldName)
    report.pinocchioRootName = str(
        cfg.robot.model.names[0]
    )
    report.baseName = str(cfg.baseName)
    report.eeName = str(cfg.eeName)
    report.TWorldModel = actual_world_model
    report.worldModelTransformError = (
        world_model_error
    )
    report.TWorldBase = np.asarray(
        fk.TWorldBase,
        dtype=float,
    ).copy()
    report.baseTransformError = (
        base_transform_error
    )
    report.fkCompositionError = float(
        fk.compositionError
    )
    report.environmentCount = len(
        obstacle.env
    )
    report.environmentNames = environment_names
    report.environmentPositionsWorld = (
        environment_positions_world
    )
    report.environmentPoseErrors = (
        environment_pose_errors
    )

    if print_summary:
        print(
            "坐标契约通过：world={}，base={}，TCP={}，"
            "环境对象={}。".format(
                report.worldName,
                report.baseName,
                report.eeName,
                report.environmentCount,
            )
        )

    return report


def suggest_base_placement(cfg, region, settings):
    """
    对应 MATLAB suggestBasePlacement。

    注意：
        这是只考虑制造商工作空间尺寸的几何建议，不检查碰撞、IK 连通性、
        安装结构或线缆约束。
    """
    body_name = str(
        cfg.manufacturer.workspaceCenterBody
    )

    world_m_center = cfg.robot.world_frame_placement(
        np.asarray(
            cfg.qHome,
            dtype=float,
        ).reshape(-1),
        body_name,
    )

    current_center = np.asarray(
        world_m_center.translation,
        dtype=float,
    ).reshape(3)

    region_center = np.asarray(
        region.xyz,
        dtype=float,
    ).reshape(3)
    direction = (
        region_center - current_center
    )

    if np.linalg.norm(direction) < 1.0e-9:
        direction = np.asarray(
            cfg.frames.TWorldBase,
            dtype=float,
        )[:3, 0].reshape(3)

    direction_norm = float(
        np.linalg.norm(direction)
    )
    if direction_norm < 1.0e-12:
        return np.full(3, np.nan, dtype=float)

    unit_direction = (
        direction / direction_norm
    )

    region_size = np.asarray(
        region.size,
        dtype=float,
    ).reshape(3)

    half_diagonal = (
        0.5
        * float(np.linalg.norm(region_size))
    )
    half_radial_diagonal = (
        0.5
        * float(
            np.linalg.norm(region_size[:2])
        )
    )

    minimum_distance = (
        float(
            cfg.manufacturer.workspaceInnerCylinderRadius
        )
        + half_radial_diagonal
        + float(settings.placementMargin)
    )
    maximum_distance = (
        float(cfg.manufacturer.maximumReach)
        - half_diagonal
        - float(settings.placementMargin)
    )

    if maximum_distance <= 0.0:
        return np.full(3, np.nan, dtype=float)

    desired_distance = min(
        max(direction_norm, minimum_distance),
        maximum_distance,
    )
    suggested_center = (
        region_center
        - unit_direction * desired_distance
    )
    base_shift = (
        suggested_center - current_center
    )

    return (
        np.asarray(
            cfg.frames.baseXYZWorld,
            dtype=float,
        ).reshape(3)
        + base_shift
    )


def assess_harvest_workspace_prior(
    cfg,
    obstacle,
    workspace_checker=None,
    ik_solver=None,
):
    """
    对采摘长方体区域执行规则网格可达性先验审计。

    这不是在线碰撞规划：
        - geometryAccepted 来自 check_goal_workspace；
        - IK 阶段明确不传 obstacle；
        - boundedIK 只表示存在满足规划关节限制的精确位姿 IK。
    """
    region = cfg.environment.harvestRegion
    settings = region.priorCheck

    grid_size = np.asarray(
        settings.gridSize,
        dtype=int,
    ).reshape(-1)

    if (
        grid_size.size != 3
        or np.any(grid_size < 2)
    ):
        raise ValueError(
            "harvestRegion.priorCheck.gridSize must contain "
            "three integers >= 2."
        )

    region_size = np.asarray(
        region.size,
        dtype=float,
    ).reshape(3)

    axes_local = [
        np.linspace(
            -0.5 * region_size[index],
            0.5 * region_size[index],
            int(grid_size[index]),
        )
        for index in range(3)
    ]

    grid_x, grid_y, grid_z = np.meshgrid(
        axes_local[0],
        axes_local[1],
        axes_local[2],
        indexing="ij",
    )
    points_local = np.column_stack(
        [
            grid_x.reshape(-1),
            grid_y.reshape(-1),
            grid_z.reshape(-1),
        ]
    )

    t_world_region = _pose_matrix(
        region.xyz,
        region.rpy,
    )
    points_world_h = np.dot(
        t_world_region,
        np.column_stack(
            [
                points_local,
                np.ones(
                    points_local.shape[0],
                    dtype=float,
                ),
            ]
        ).T,
    )
    points_world = (
        points_world_h[:3, :].T
    )
    number_of_points = int(
        points_world.shape[0]
    )

    workspace_checker = resolve_callable(
        workspace_checker,
        ".workspace_checks",
        "check_goal_workspace",
        "check_goal_workspace",
    )

    if ik_solver is None:
        from .inverse_kinematics import e03_ik
        ik_solver = e03_ik

    geometry_accepted = np.zeros(
        number_of_points,
        dtype=bool,
    )
    bounded_ik = np.zeros(
        number_of_points,
        dtype=bool,
    )
    reasons = [
        "" for _ in range(number_of_points)
    ]
    ik_reasons = [
        "" for _ in range(number_of_points)
    ]

    target_rpy = np.asarray(
        settings.targetRPYWorld,
        dtype=float,
    ).reshape(3)

    for point_index in range(number_of_points):
        target_transform = _pose_matrix(
            points_world[point_index, :],
            target_rpy,
        )

        geometry = workspace_checker(
            cfg,
            obstacle,
            target_transform,
        )
        geometry_accepted[point_index] = bool(
            geometry.accepted
        )
        reasons[point_index] = str(
            geometry.reason
        )

        if not geometry_accepted[point_index]:
            continue

        ik_options = cfg.ik.copy()
        ik_options.initialGuess = np.asarray(
            cfg.qPlanningStart,
            dtype=float,
        ).reshape(-1).copy()
        ik_options.obstacle = None
        ik_options.maxSolveTime = float(
            settings.ikTimePerPoint
        )
        ik_options.maxSeedConfigurations = int(
            settings.ikSeedCount
        )
        ik_options.maxAttempts = int(
            settings.ikSeedCount
        )
        ik_options.returnFirstValid = True
        ik_options.maxGoalCandidates = 1
        ik_options.allowAdaptiveApproach = False
        ik_options.allowEquivalentToolRoll = False
        ik_options.allowPositionOnlyFallback = False
        ik_options.positionOnlyReserveTime = min(
            0.10,
            0.25
            * float(settings.ikTimePerPoint),
        )
        ik_options.numericReserveTime = min(
            0.10,
            0.25
            * float(settings.ikTimePerPoint),
        )
        ik_options.useAnalyticalIK = False

        _, ik_result = ik_solver(
            cfg,
            target_transform,
            ik_options,
        )
        bounded_ik[point_index] = bool(
            ik_result.success
        )
        ik_reasons[point_index] = str(
            ik_result.reason
        )

    report = ConfigNode()
    report.samplePointsWorld = points_world
    report.geometryAccepted = geometry_accepted
    report.boundedIK = bounded_ik
    report.geometryReasons = reasons
    report.ikReasons = ik_reasons
    report.numberOfSamples = number_of_points
    report.geometryCoverage = float(
        np.mean(geometry_accepted)
    )
    report.boundedIKCoverage = float(
        np.mean(bounded_ik)
    )
    report.allGeometryReachable = bool(
        np.all(geometry_accepted)
    )
    report.allBoundedIKReachable = bool(
        np.all(bounded_ik)
    )
    report.allRegionPriorReachable = bool(
        report.allGeometryReachable
        and report.allBoundedIKReachable
    )
    report.failedGeometryPoints = points_world[
        np.logical_not(geometry_accepted),
        :
    ].copy()
    report.failedIKPoints = points_world[
        np.logical_and(
            geometry_accepted,
            np.logical_not(bounded_ik),
        ),
        :
    ].copy()
    report.environmentBlockedMask = np.asarray(
        [
            reason
            == "goal_tool_inside_environment_obstacle"
            for reason in reasons
        ],
        dtype=bool,
    )
    report.environmentBlockedCount = int(
        np.count_nonzero(
            report.environmentBlockedMask
        )
    )
    report.baseAdjustmentApplicable = bool(
        report.environmentBlockedCount == 0
    )

    if report.baseAdjustmentApplicable:
        report.suggestedBaseXYZWorld = (
            suggest_base_placement(
                cfg,
                region,
                settings,
            )
        )
    else:
        report.suggestedBaseXYZWorld = np.full(
            3,
            np.nan,
            dtype=float,
        )

    return report


# MATLAB 名称兼容别名。
validateWorldFrameContract = validate_world_frame_contract
assessHarvestWorkspacePrior = assess_harvest_workspace_prior
suggestBasePlacement = suggest_base_placement
