#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RRT 障碍物和 Pinocchio/HPP-FCL 碰撞环境构建。

对应 MATLAB：
    obstacle_create.m

主要替代关系：

    collisionBox(Lx,Ly,Lz)
        -> hppfcl.Box / coal.Box

    collisionObject.Pose
        -> Pinocchio GeometryObject.placement

    MATLAB cell 数组 fixed.env
        -> Python list[ConfigNode]

    rigidBodyTree + world collision objects
        -> 一个组合 GeometryModel：
           - 前半部分为机器人碰撞几何；
           - 后半部分为固定/动态环境几何；
           - CollisionPair 明确区分自碰撞和机器人-环境碰撞。

世界坐标处理：

    环境定义首先转换到 ROS world：
        world_M_object

    Pinocchio GeometryObject 附着到 universe joint 0，因此 placement 必须
    使用 model/universe 坐标：
        model_M_object = model_M_world * world_M_object

输出 obstacle 保留原 MATLAB 主要字段：

    obstacle.robot
    obstacle.fixed.env
    obstacle.fixed.metadata
    obstacle.dynamic.env
    obstacle.env
    obstacle.qMin / qMax
    obstacle.Weight
    obstacle.collision parameters
    obstacle.statistics

并新增：

    obstacle.geometryModel
    obstacle.geometryData
    obstacle.pairMetadata
    obstacle.selfPairIndices
    obstacle.environmentPairIndices
"""

from __future__ import absolute_import, division, print_function

import math

import numpy as np
import pinocchio as pin

from .collision_utils import (
    add_collision_pair,
    canonical_name_pair,
    clear_collision_pairs,
    clone_geometry_model,
    collision_pair_indices,
    geometry_owner_name,
    geometry_parent_joint,
    make_geometry_object,
    require_collision_library,
    stable_unique_strings,
)
from .config_node import ConfigNode
from .kinematics_utils import (
    matrix_to_se3,
    pose_matrix_from_xyz_rpy,
    se3_to_matrix,
)


class ObstacleEnvironment(ConfigNode):
    """
    保存规划和碰撞环境。

    IK 和 RRT 可以直接把本对象作为状态有效性回调来源：

        obstacle.is_state_valid(q)
        obstacle.state_validity_callback(q)
    """

    def is_state_valid(self, q):
        from .state_validity import rrt_state_valid

        return rrt_state_valid(q, self)

    def state_validity_callback(self, q):
        return self.is_state_valid(q)


def _require_cfg_fields(cfg):
    required_fields = [
        "robot",
        "qPlanMin",
        "qPlanMax",
        "rrt",
        "collision",
        "environment",
    ]

    for field_name in required_fields:
        if not hasattr(cfg, field_name):
            raise ValueError(
                "cfg is missing required field '{}'.".format(
                    field_name
                )
            )

    if cfg.robot is None:
        raise ValueError(
            "cfg.robot is None. Call e03_config(load_robot_model=True)."
        )

    if cfg.robot.collision_model is None:
        raise ValueError(
            "The robot was loaded without a collision GeometryModel."
        )


def validate_size(size_vector, name):
    """对应 MATLAB validateSize。"""
    size_vector = np.asarray(
        size_vector,
        dtype=float,
    ).reshape(-1)

    if size_vector.size != 3:
        raise ValueError(
            "{}.size must contain [Lx,Ly,Lz].".format(name)
        )

    if (
        not np.all(np.isfinite(size_vector))
        or np.any(size_vector <= 0.0)
    ):
        raise ValueError(
            "{} dimensions must be finite positive values.".format(
                name
            )
        )

    return size_vector


def validate_safety_margin(margin_vector, name):
    """对应 MATLAB validateSafetyMargin。"""
    margin_vector = np.asarray(
        margin_vector,
        dtype=float,
    ).reshape(-1)

    if margin_vector.size == 1:
        margin_vector = np.repeat(
            margin_vector,
            3,
        )

    if margin_vector.size != 3:
        raise ValueError(
            "{}.safetyMargin must be a scalar or length-3 vector.".format(
                name
            )
        )

    if (
        not np.all(np.isfinite(margin_vector))
        or np.any(margin_vector < 0.0)
    ):
        raise ValueError(
            "{} safety margin must be finite and non-negative.".format(
                name
            )
        )

    return margin_vector


def resolve_world_pose(definition, cfg):
    """
    对应 MATLAB resolveWorldPose(definition,cfg)。

    definition.frame 可以为：
        cfg.worldName / cfg.frames.worldName
        cfg.baseName
    """
    local_matrix = pose_matrix_from_xyz_rpy(
        definition.xyz,
        definition.rpy,
    )
    frame_name = str(definition.frame)

    world_names = [
        str(cfg.worldName),
        str(cfg.frames.worldName),
        "world",
    ]

    if frame_name in world_names:
        return matrix_to_se3(
            local_matrix,
            "{} world pose".format(definition.name),
        )

    if frame_name == str(cfg.baseName):
        local_placement = matrix_to_se3(
            local_matrix,
            "{} base pose".format(definition.name),
        )
        return cfg.frames.worldMBase * local_placement

    raise ValueError(
        "Environment object '{}' uses unknown frame '{}'.".format(
            definition.name,
            frame_name,
        )
    )


def _robot_name_exists(model, name):
    name = str(name)

    if hasattr(model, "existFrame") and model.existFrame(name):
        return True

    if hasattr(model, "existJointName"):
        try:
            return bool(model.existJointName(name))
        except Exception:
            pass

    return name in [str(value) for value in model.names]


def _joint_is_direct_parent(model, joint_a, joint_b):
    """
    判断两个几何所属关节是否相同或直接父子。

    Pinocchio addAllCollisionPairs 本身不会加入同一 parent joint 的几何对。
    MATLAB skipParentCollision=true 时还需要跳过直接父子关节。
    """
    joint_a = int(joint_a)
    joint_b = int(joint_b)

    if joint_a == joint_b:
        return True

    if joint_a < 0 or joint_b < 0:
        return False

    try:
        parent_a = int(model.parents[joint_a])
        parent_b = int(model.parents[joint_b])
    except Exception:
        return False

    return parent_a == joint_b or parent_b == joint_a


def _normalise_allowed_self_pairs(cfg, model):
    allowed_pairs = []
    valid_names = set(
        [str(frame.name) for frame in model.frames]
        + [str(name) for name in model.names]
    )

    for raw_pair in cfg.collision.allowedPairs:
        if len(raw_pair) != 2:
            raise ValueError(
                "Each collision.allowedPairs item must contain two names."
            )

        name_a = str(raw_pair[0])
        name_b = str(raw_pair[1])

        unknown = [
            name
            for name in (name_a, name_b)
            if name not in valid_names
        ]
        if unknown:
            raise ValueError(
                "collision.allowedPairs contains unknown robot names: "
                "{}.".format(", ".join(unknown))
            )

        allowed_pairs.append(
            canonical_name_pair(name_a, name_b)
        )

    return set(allowed_pairs)


def _add_environment_box(
    obstacle,
    cfg,
    name,
    object_type,
    physical_size,
    planning_size,
    world_placement,
):
    collision_lib = require_collision_library()

    model_placement = (
        cfg.frames.modelMWorld
        * world_placement
    )

    geometry_name = "environment__{}".format(str(name))
    box_geometry = collision_lib.Box(
        float(planning_size[0]),
        float(planning_size[1]),
        float(planning_size[2]),
    )

    geometry_object = make_geometry_object(
        geometry_name,
        0,
        0,
        model_placement,
        box_geometry,
    )

    geometry_id = int(
        obstacle.geometryModel.addGeometryObject(
            geometry_object
        )
    )

    environment_object = ConfigNode()
    environment_object.name = str(name)
    environment_object.type = str(object_type)
    environment_object.geometryName = geometry_name
    environment_object.geometryId = geometry_id
    environment_object.physicalSize = np.asarray(
        physical_size,
        dtype=float,
    ).reshape(3)
    environment_object.planningSize = np.asarray(
        planning_size,
        dtype=float,
    ).reshape(3)
    environment_object.worldPlacement = world_placement.copy()
    environment_object.modelPlacement = model_placement.copy()
    environment_object.TWorldObject = se3_to_matrix(
        world_placement
    )
    environment_object.TModelObject = se3_to_matrix(
        model_placement
    )

    return environment_object


def _append_fixed_object(obstacle, environment_object):
    obstacle.fixed.env.append(environment_object)

    metadata = ConfigNode()
    metadata.name = environment_object.name
    metadata.type = environment_object.type
    metadata.physicalSize = (
        environment_object.physicalSize.copy()
    )
    metadata.planningSize = (
        environment_object.planningSize.copy()
    )
    metadata.geometryId = int(
        environment_object.geometryId
    )
    metadata.TWorldObject = (
        environment_object.TWorldObject.copy()
    )

    obstacle.fixed.metadata.append(metadata)


def _build_collision_pairs(obstacle, cfg):
    """
    构造精确碰撞对，并生成与 pair id 一一对应的元数据。

    自碰撞：
        只在机器人碰撞几何之间构造；
        跳过同一关节、直接父子关节和 allowedPairs。

    环境碰撞：
        每个机器人碰撞几何与每个环境碰撞体构造一对；
        允许的 base-support 接触仍保留在 GeometryModel 中，由后端在
        分类时精确移除，以便生成诊断信息。
    """
    model = obstacle.robot.model
    geometry_model = obstacle.geometryModel

    allowed_self_pairs = _normalise_allowed_self_pairs(
        cfg,
        model,
    )

    robot_geometry_count = int(
        obstacle.robotGeometryCount
    )

    for first in range(robot_geometry_count):
        first_object = geometry_model.geometryObjects[first]
        first_owner = geometry_owner_name(
            model,
            first_object,
        )
        first_joint = geometry_parent_joint(first_object)

        for second in range(first + 1, robot_geometry_count):
            second_object = geometry_model.geometryObjects[second]
            second_owner = geometry_owner_name(
                model,
                second_object,
            )
            second_joint = geometry_parent_joint(second_object)

            if first_joint == second_joint:
                continue

            if bool(obstacle.skipParentCollision) and (
                _joint_is_direct_parent(
                    model,
                    first_joint,
                    second_joint,
                )
            ):
                continue

            if canonical_name_pair(
                first_owner,
                second_owner,
            ) in allowed_self_pairs:
                continue

            add_collision_pair(
                geometry_model,
                first,
                second,
            )

    for robot_geometry_id in range(robot_geometry_count):
        for environment_object in obstacle.env:
            add_collision_pair(
                geometry_model,
                robot_geometry_id,
                int(environment_object.geometryId),
            )

    obstacle.geometryData = pin.GeometryData(
        geometry_model
    )

    environment_by_geometry_id = {
        int(environment_object.geometryId):
            environment_object
        for environment_object in obstacle.env
    }

    pair_metadata = []
    self_pair_indices = []
    environment_pair_indices = []

    robot_body_names = []
    robot_body_index = {}

    for geometry_id in range(robot_geometry_count):
        owner_name = geometry_owner_name(
            model,
            geometry_model.geometryObjects[geometry_id],
        )
        if owner_name not in robot_body_index:
            robot_body_index[owner_name] = len(robot_body_names)
            robot_body_names.append(owner_name)

    environment_names = [
        str(environment_object.name)
        for environment_object in obstacle.env
    ]
    environment_name_index = {
        name: index
        for index, name in enumerate(environment_names)
    }

    for pair_id, pair in enumerate(
        geometry_model.collisionPairs
    ):
        first, second = collision_pair_indices(pair)
        metadata = ConfigNode()
        metadata.pairId = int(pair_id)
        metadata.firstGeometryId = int(first)
        metadata.secondGeometryId = int(second)

        first_is_robot = first < robot_geometry_count
        second_is_robot = second < robot_geometry_count

        if first_is_robot and second_is_robot:
            metadata.kind = "self"
            metadata.firstBodyName = geometry_owner_name(
                model,
                geometry_model.geometryObjects[first],
            )
            metadata.secondBodyName = geometry_owner_name(
                model,
                geometry_model.geometryObjects[second],
            )
            self_pair_indices.append(int(pair_id))

        elif first_is_robot != second_is_robot:
            metadata.kind = "environment"

            if first_is_robot:
                robot_geometry_id = first
                environment_geometry_id = second
            else:
                robot_geometry_id = second
                environment_geometry_id = first

            environment_object = environment_by_geometry_id[
                environment_geometry_id
            ]
            robot_body_name = geometry_owner_name(
                model,
                geometry_model.geometryObjects[
                    robot_geometry_id
                ],
            )

            metadata.robotGeometryId = int(
                robot_geometry_id
            )
            metadata.environmentGeometryId = int(
                environment_geometry_id
            )
            metadata.robotBodyName = robot_body_name
            metadata.environmentName = str(
                environment_object.name
            )
            metadata.robotBodyIndex = int(
                robot_body_index[robot_body_name]
            )
            metadata.environmentIndex = int(
                environment_name_index[
                    metadata.environmentName
                ]
            )
            environment_pair_indices.append(int(pair_id))

        else:
            # 当前 obstacle_create 不添加 environment-environment 对。
            metadata.kind = "environment_environment"

        pair_metadata.append(metadata)

    obstacle.pairMetadata = pair_metadata
    obstacle.selfPairIndices = self_pair_indices
    obstacle.environmentPairIndices = environment_pair_indices
    obstacle.robotCollisionBodyNames = robot_body_names
    obstacle.environmentNames = environment_names


def obstacle_create(cfg):
    """
    创建 RRT 碰撞环境。

    参数：
        cfg:
            e03_config(load_robot_model=True) 返回的配置。

    返回：
        ObstacleEnvironment
    """
    _require_cfg_fields(cfg)
    require_collision_library()

    obstacle = ObstacleEnvironment()

    obstacle.robot = cfg.robot

    # RRT 有效状态使用安全规划范围，而不是机械极限。
    obstacle.qMin = np.asarray(
        cfg.qPlanMin,
        dtype=float,
    ).reshape(-1)
    obstacle.qMax = np.asarray(
        cfg.qPlanMax,
        dtype=float,
    ).reshape(-1)
    obstacle.nq = int(obstacle.qMin.size)

    obstacle.maxIterations = int(
        cfg.rrt.maxIterations
    )
    obstacle.connectTolerance = float(
        getattr(cfg.rrt, "connectTolerance", 0.0)
    )

    obstacle.Weight = np.asarray(
        cfg.rrt.distanceWeight,
        dtype=float,
    ).reshape(-1)

    if (
        obstacle.Weight.size != obstacle.nq
        or not np.all(np.isfinite(obstacle.Weight))
        or np.any(obstacle.Weight <= 0.0)
    ):
        raise ValueError(
            "cfg.rrt.distanceWeight must contain {} finite "
            "positive values.".format(obstacle.nq)
        )

    obstacle.stepSize = float(cfg.rrt.extendStep)
    obstacle.goalBias = float(cfg.rrt.goalBias)
    obstacle.randomSeed = int(cfg.rrt.randomSeed)

    obstacle.dynamicDomain = ConfigNode.from_mapping(
        {
            "enabled": bool(cfg.rrt.useDynamicDomain),
            "radius": float(cfg.rrt.dynamicDomainRadius),
            "shrinkFactor": float(
                cfg.rrt.dynamicDomainShrinkFactor
            ),
            "minimumRadius": float(
                cfg.rrt.minimumDynamicDomainRadius
            ),
        }
    )

    obstacle.bridgeTest = ConfigNode.from_mapping(
        {
            "enabled": bool(cfg.rrt.useBridgeTest),
            "period": int(cfg.rrt.bridgeTestPeriod),
            "radius": float(cfg.rrt.bridgeTestRadius),
            "attempts": int(cfg.rrt.bridgeTestAttempts),
            "failureCooldownThreshold": int(
                cfg.rrt.bridgeFailureCooldownThreshold
            ),
            "cooldownMultiplier": int(
                cfg.rrt.bridgeCooldownMultiplier
            ),
        }
    )

    obstacle.directEdgeTimePerGoal = float(
        cfg.rrt.directEdgeTimePerGoal
    )

    # 碰撞参数。
    obstacle.backend = str(cfg.collision.backend)
    obstacle.SelfCollision = bool(
        cfg.collision.checkSelfCollision
    )
    obstacle.checkEnvironment = bool(
        cfg.collision.checkEnvironment
    )
    obstacle.skipParentCollision = bool(
        cfg.collision.skipParentCollision
    )
    obstacle.allowedPairs = [
        [str(pair[0]), str(pair[1])]
        for pair in cfg.collision.allowedPairs
    ]
    obstacle.minimumDistance = float(
        cfg.collision.minimumDistance
    )
    obstacle.validationStep = float(
        cfg.collision.validationStep
    )
    obstacle.maxJointStep = float(
        cfg.collision.maxJointStep
    )
    obstacle.maxEdgeSamples = int(
        cfg.collision.maxEdgeSamples
    )
    obstacle.zeroEdgeTolerance = float(
        cfg.collision.zeroEdgeTolerance
    )
    obstacle.computeMinimumDistances = bool(
        getattr(
            cfg.collision,
            "computeMinimumDistances",
            False,
        )
    )
    obstacle.fastEnvironmentFirst = bool(
        getattr(
            cfg.collision,
            "fastEnvironmentFirst",
            True,
        )
    )

    if obstacle.backend not in (
        "pinocchio_hppfcl",
        "pinocchio_coal",
    ):
        raise ValueError(
            "Unsupported Python collision backend: '{}'.".format(
                obstacle.backend
            )
        )

    obstacle.geometryModel = clone_geometry_model(
        obstacle.robot.collision_model
    )
    clear_collision_pairs(obstacle.geometryModel)

    obstacle.robotGeometryCount = int(
        len(obstacle.geometryModel.geometryObjects)
    )

    if obstacle.robotGeometryCount == 0:
        raise ValueError(
            "The robot collision GeometryModel contains no geometries."
        )

    obstacle.fixed = ConfigNode()
    obstacle.fixed.env = []
    obstacle.fixed.metadata = []

    obstacle.dynamic = ConfigNode()
    obstacle.dynamic.active = False
    obstacle.dynamic.env = []
    obstacle.dynamic.metadata = []
    obstacle.dynamic.timestamp = float("nan")

    # 5.1 工作台。
    if bool(cfg.collision.useTable):
        physical_size = validate_size(
            cfg.environment.table.size,
            "table",
        )
        margin = float(
            cfg.collision.tableSafetyMargin
        )
        planning_size = physical_size + np.asarray(
            [2.0 * margin, 2.0 * margin, 0.0],
            dtype=float,
        )
        world_placement = resolve_world_pose(
            cfg.environment.table,
            cfg,
        )
        environment_object = _add_environment_box(
            obstacle,
            cfg,
            "table",
            "box",
            physical_size,
            planning_size,
            world_placement,
        )
        _append_fixed_object(
            obstacle,
            environment_object,
        )

    # 5.2 安装底座。
    if bool(cfg.collision.usePedestal):
        physical_size = validate_size(
            cfg.environment.pedestal.size,
            "pedestal",
        )
        margin = float(
            cfg.collision.pedestalSafetyMargin
        )
        planning_size = physical_size + np.asarray(
            [2.0 * margin, 2.0 * margin, 0.0],
            dtype=float,
        )
        world_placement = resolve_world_pose(
            cfg.environment.pedestal,
            cfg,
        )
        environment_object = _add_environment_box(
            obstacle,
            cfg,
            "pedestal",
            "box",
            physical_size,
            planning_size,
            world_placement,
        )
        _append_fixed_object(
            obstacle,
            environment_object,
        )

    # 5.3 通用长方体障碍物。
    if bool(cfg.collision.useBoxes):
        if (
            not hasattr(cfg.environment, "boxes")
            or len(cfg.environment.boxes) == 0
        ):
            raise ValueError(
                "collision.useBoxes=true but environment.boxes is empty."
            )

        for current_box in cfg.environment.boxes:
            if (
                hasattr(current_box, "enabled")
                and not bool(current_box.enabled)
            ):
                continue

            name = str(current_box.name)
            physical_size = validate_size(
                current_box.size,
                name,
            )

            if hasattr(current_box, "safetyMargin"):
                safety_margin = (
                    current_box.safetyMargin
                )
            else:
                safety_margin = (
                    cfg.collision.defaultBoxSafetyMargin
                )

            safety_margin = validate_safety_margin(
                safety_margin,
                name,
            )
            planning_size = (
                physical_size
                + 2.0 * safety_margin
            )

            object_type = str(
                getattr(current_box, "type", "box")
            )
            if object_type not in (
                "box",
                "forbidden_box",
            ):
                raise ValueError(
                    "Environment object '{}' has unsupported type "
                    "'{}'.".format(name, object_type)
                )

            world_placement = resolve_world_pose(
                current_box,
                cfg,
            )
            environment_object = _add_environment_box(
                obstacle,
                cfg,
                name,
                object_type,
                physical_size,
                planning_size,
                world_placement,
            )
            _append_fixed_object(
                obstacle,
                environment_object,
            )

    # 当前总环境。动态障碍物后续加入后需要重新构造 GeometryModel。
    obstacle.env = (
        list(obstacle.fixed.env)
        + list(obstacle.dynamic.env)
    )

    if len(obstacle.fixed.env) != len(
        obstacle.fixed.metadata
    ):
        raise RuntimeError(
            "Fixed environment geometry count does not match metadata."
        )

    # 安装接触白名单。
    raw_allowed_objects = list(
        getattr(
            cfg.collision,
            "allowedBaseContactObjects",
            [],
        )
    )
    valid_support_names = set(["table", "pedestal"])
    unknown_objects = [
        str(name)
        for name in raw_allowed_objects
        if str(name) not in valid_support_names
    ]
    if unknown_objects:
        raise ValueError(
            "Unknown allowed base-contact objects: {}.".format(
                ", ".join(unknown_objects)
            )
        )

    existing_environment_names = [
        str(environment_object.name)
        for environment_object in obstacle.env
    ]
    obstacle.allowedBaseContactObjects = [
        str(name)
        for name in raw_allowed_objects
        if str(name) in existing_environment_names
    ]

    raw_allowed_bodies = list(
        getattr(
            cfg.collision,
            "allowedBaseContactBodies",
            [
                getattr(
                    cfg.collision,
                    "allowedBaseContactBodyName",
                    "elfin_base_link",
                )
            ],
        )
    )

    for body_name in raw_allowed_bodies:
        if not _robot_name_exists(
            obstacle.robot.model,
            body_name,
        ):
            raise ValueError(
                "Allowed base-contact body '{}' does not exist "
                "in the Pinocchio model.".format(body_name)
            )

    obstacle.allowedBaseContactBodies = (
        stable_unique_strings(raw_allowed_bodies)
    )
    obstacle.allowedBaseContactBodyName = (
        "elfin_base_link"
    )

    _build_collision_pairs(
        obstacle,
        cfg,
    )

    obstacle.phase = "fixed_environment_only"

    obstacle.statistics = ConfigNode.from_mapping(
        {
            "stateChecks": 0,
            "edgeChecks": 0,
            "collisionChecks": 0,
        }
    )

    return obstacle


# MATLAB 名称兼容别名。
validateSize = validate_size
validateSafetyMargin = validate_safety_margin
resolveWorldPose = resolve_world_pose
