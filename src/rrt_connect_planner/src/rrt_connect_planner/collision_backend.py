#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pinocchio/HPP-FCL 单关节状态碰撞后端。

对应 MATLAB：
    collision_backend_check.m

与 MATLAB 后端的差异：

1. MATLAB checkCollision 一次返回汇总状态或距离矩阵，因此为了识别
   “允许的基座-支撑物接触”，旧代码需要 Exhaustive 模式和矩阵解析。

2. Pinocchio GeometryModel 显式保存 CollisionPair。本实现可以逐对检查，
   因而即使启用 allowedBaseContactBodies/Objects，也能准确跳过指定对，
   不需要为了分类白名单而强制计算全部距离。

3. 快速模式采用严格的 environment_then_self 顺序：
       - 先检查机器人-环境碰撞；
       - 若发现非白名单环境碰撞，立即返回；
       - 环境无碰撞时再检查机器人自碰撞。
   该短路只减少计算，不改变有效/无效语义。

4. 当 minimumDistance>0 或 computeMinimumDistances=true 时，计算所有相关
   CollisionPair 的最小距离，并排除允许安装接触对。
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .collision_utils import (
    compute_pair_collision,
    compute_pair_distance,
    stable_unique_strings,
    update_geometry_placements,
)
from .config_node import ConfigNode


def _empty_backend_result(obstacle):
    result = ConfigNode()
    result.success = False
    result.selfCollision = False
    result.environmentCollision = False
    result.safetyDistanceViolation = False
    result.minimumSelfDistance = float("inf")
    result.minimumEnvironmentDistance = float("inf")
    result.exceptionMessage = ""
    result.exceptionIdentifier = ""
    result.distanceComputed = False
    result.fastModeUsed = False
    result.fastModeExact = False
    result.rawStatus = np.zeros(
        len(obstacle.pairMetadata),
        dtype=bool,
    )
    result.fastPassOrder = ""
    result.classificationShortCircuited = False
    result.collidingSelfPairs = []
    result.collidingEnvironmentPairs = []
    result.allowedBaseContactPairsRemoved = []
    result.environmentCollisionMask = np.zeros(
        (
            len(obstacle.robotCollisionBodyNames),
            len(obstacle.environmentNames),
        ),
        dtype=bool,
    )
    return result


def resolve_environment_names(obstacle):
    """对应 MATLAB resolveEnvironmentNames。"""
    if hasattr(obstacle, "environmentNames"):
        return [
            str(name)
            for name in obstacle.environmentNames
        ]

    names = []

    if (
        hasattr(obstacle, "fixed")
        and hasattr(obstacle.fixed, "metadata")
    ):
        names.extend(
            [
                str(metadata.name)
                for metadata in obstacle.fixed.metadata
            ]
        )

    if (
        hasattr(obstacle, "dynamic")
        and hasattr(obstacle.dynamic, "metadata")
    ):
        names.extend(
            [
                str(metadata.name)
                for metadata in obstacle.dynamic.metadata
            ]
        )

    if len(names) != len(obstacle.env):
        names = [
            "environment_{}".format(index)
            for index in range(len(obstacle.env))
        ]

    return names


def normalize_allowed_base_contacts(obstacle):
    """
    对应 MATLAB normalizeAllowedBaseContacts。

    只保留当前机器人模型和当前 obstacle.env 中真实存在的名称。
    """
    robot_names = set(
        [str(frame.name) for frame in obstacle.robot.model.frames]
        + [str(name) for name in obstacle.robot.model.names]
        + list(obstacle.robotCollisionBodyNames)
    )

    if (
        hasattr(obstacle, "allowedBaseContactBodies")
        and obstacle.allowedBaseContactBodies
    ):
        allowed_bodies = list(
            obstacle.allowedBaseContactBodies
        )
    elif (
        hasattr(obstacle, "allowedBaseContactBodyName")
        and obstacle.allowedBaseContactBodyName
    ):
        allowed_bodies = [
            str(obstacle.allowedBaseContactBodyName),
            "elfin_base_link",
            "elfin_base",
        ]
    else:
        allowed_bodies = [
            "elfin_base_link",
            "elfin_base",
            "base_link",
        ]

    obstacle.allowedBaseContactBodies = [
        name
        for name in stable_unique_strings(allowed_bodies)
        if name in robot_names
    ]

    environment_names = set(
        resolve_environment_names(obstacle)
    )

    raw_allowed_objects = list(
        getattr(
            obstacle,
            "allowedBaseContactObjects",
            [],
        )
    )
    obstacle.allowedBaseContactObjects = [
        name
        for name in stable_unique_strings(raw_allowed_objects)
        if name in environment_names
    ]

    return obstacle


def _is_allowed_environment_pair(metadata, obstacle):
    return (
        str(metadata.robotBodyName)
        in obstacle.allowedBaseContactBodies
        and str(metadata.environmentName)
        in obstacle.allowedBaseContactObjects
    )


def _append_unique_pair(pair_list, name_a, name_b):
    pair = [str(name_a), str(name_b)]
    if pair not in pair_list:
        pair_list.append(pair)


def _mark_environment_collision(
    result,
    metadata,
    allowed,
):
    if allowed:
        _append_unique_pair(
            result.allowedBaseContactPairsRemoved,
            metadata.robotBodyName,
            metadata.environmentName,
        )
        return

    result.environmentCollisionMask[
        int(metadata.robotBodyIndex),
        int(metadata.environmentIndex),
    ] = True

    _append_unique_pair(
        result.collidingEnvironmentPairs,
        metadata.robotBodyName,
        metadata.environmentName,
    )
    result.environmentCollision = True


def _mark_self_collision(result, metadata):
    _append_unique_pair(
        result.collidingSelfPairs,
        metadata.firstBodyName,
        metadata.secondBodyName,
    )
    result.selfCollision = True


def _compute_fast_collision_only(q, obstacle, result):
    """
    严格快速模式：环境优先，然后自碰撞。

    允许的 base-support 接触被精确过滤，不会触发状态无效。
    """
    result.fastModeUsed = True
    result.fastModeExact = True
    result.fastPassOrder = "environment_then_self"

    if (
        bool(obstacle.checkEnvironment)
        and len(obstacle.environmentPairIndices) > 0
    ):
        for pair_id in obstacle.environmentPairIndices:
            metadata = obstacle.pairMetadata[int(pair_id)]
            collision = compute_pair_collision(
                obstacle.geometryModel,
                obstacle.geometryData,
                pair_id,
            )
            result.rawStatus[int(pair_id)] = collision

            if not collision:
                continue

            allowed = _is_allowed_environment_pair(
                metadata,
                obstacle,
            )
            _mark_environment_collision(
                result,
                metadata,
                allowed,
            )

            if not allowed:
                result.minimumEnvironmentDistance = 0.0
                result.classificationShortCircuited = bool(
                    obstacle.SelfCollision
                )
                result.success = True
                return result

    if (
        bool(obstacle.SelfCollision)
        and len(obstacle.selfPairIndices) > 0
    ):
        for pair_id in obstacle.selfPairIndices:
            metadata = obstacle.pairMetadata[int(pair_id)]
            collision = compute_pair_collision(
                obstacle.geometryModel,
                obstacle.geometryData,
                pair_id,
            )
            result.rawStatus[int(pair_id)] = collision

            if collision:
                _mark_self_collision(
                    result,
                    metadata,
                )
                result.minimumSelfDistance = 0.0
                result.success = True
                return result

    result.success = True
    return result


def _compute_exhaustive(q, obstacle, result, compute_distances):
    """
    完整检查模式。

    每个相关 CollisionPair 都会检查。需要距离时，允许安装接触对不参与
    minimumEnvironmentDistance，也不参与 safetyDistanceViolation。
    """
    if bool(obstacle.checkEnvironment):
        for pair_id in obstacle.environmentPairIndices:
            metadata = obstacle.pairMetadata[int(pair_id)]
            allowed = _is_allowed_environment_pair(
                metadata,
                obstacle,
            )

            collision = compute_pair_collision(
                obstacle.geometryModel,
                obstacle.geometryData,
                pair_id,
            )
            result.rawStatus[int(pair_id)] = collision

            if collision:
                _mark_environment_collision(
                    result,
                    metadata,
                    allowed,
                )

            if allowed:
                # 合法安装接触既不构成碰撞失败，也不参与最小安全距离。
                continue

            if collision:
                distance = 0.0
            elif compute_distances:
                distance = compute_pair_distance(
                    obstacle.geometryModel,
                    obstacle.geometryData,
                    pair_id,
                )
            else:
                distance = float("inf")

            result.minimumEnvironmentDistance = min(
                result.minimumEnvironmentDistance,
                distance,
            )

    if bool(obstacle.SelfCollision):
        for pair_id in obstacle.selfPairIndices:
            metadata = obstacle.pairMetadata[int(pair_id)]

            collision = compute_pair_collision(
                obstacle.geometryModel,
                obstacle.geometryData,
                pair_id,
            )
            result.rawStatus[int(pair_id)] = collision

            if collision:
                _mark_self_collision(
                    result,
                    metadata,
                )
                distance = 0.0
            elif compute_distances:
                distance = compute_pair_distance(
                    obstacle.geometryModel,
                    obstacle.geometryData,
                    pair_id,
                )
            else:
                distance = float("inf")

            result.minimumSelfDistance = min(
                result.minimumSelfDistance,
                distance,
            )

    result.distanceComputed = bool(compute_distances)

    if float(obstacle.minimumDistance) > 0.0:
        minimum_distance = float(
            obstacle.minimumDistance
        )

        result.safetyDistanceViolation = bool(
            (
                result.minimumSelfDistance
                < minimum_distance
            )
            or (
                result.minimumEnvironmentDistance
                < minimum_distance
            )
        )

    result.success = True
    return result


def collision_backend_check(q, obstacle):
    """
    检查一个关节构型的自碰撞、环境碰撞和安全距离。

    返回字段与 MATLAB 版本保持一致，并增加 collidingSelfPairs。
    """
    result = _empty_backend_result(obstacle)
    q = np.asarray(q, dtype=float).reshape(-1)

    try:
        if str(obstacle.backend) not in (
            "pinocchio_hppfcl",
            "pinocchio_coal",
        ):
            raise ValueError(
                "Unsupported collision backend '{}'.".format(
                    obstacle.backend
                )
            )

        obstacle = normalize_allowed_base_contacts(
            obstacle
        )

        if (
            q.size != int(obstacle.nq)
            or not np.all(np.isfinite(q))
        ):
            raise ValueError(
                "collision_backend_check received an invalid q."
            )

        if (
            obstacle.geometryData is None
            or len(obstacle.pairMetadata)
            != len(obstacle.geometryModel.collisionPairs)
        ):
            raise RuntimeError(
                "Obstacle GeometryData/pair metadata is stale. "
                "Re-run obstacle_create after changing the environment."
            )

        obstacle.statistics.collisionChecks = int(
            obstacle.statistics.collisionChecks
        ) + 1

        update_geometry_placements(
            obstacle.robot.model,
            obstacle.robot.data,
            obstacle.geometryModel,
            obstacle.geometryData,
            q,
        )

        compute_distances = bool(
            getattr(
                obstacle,
                "computeMinimumDistances",
                False,
            )
        ) or float(obstacle.minimumDistance) > 0.0

        if (
            not compute_distances
            and bool(
                getattr(
                    obstacle,
                    "fastEnvironmentFirst",
                    True,
                )
            )
        ):
            return _compute_fast_collision_only(
                q,
                obstacle,
                result,
            )

        return _compute_exhaustive(
            q,
            obstacle,
            result,
            compute_distances,
        )

    except Exception as exc:
        result.exceptionMessage = str(exc)
        result.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        return result


# MATLAB 名称兼容别名。
collisionBackendCheck = collision_backend_check
