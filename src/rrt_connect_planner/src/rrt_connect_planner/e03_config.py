#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E03 单臂运动规划配置。

对应 MATLAB 文件：
    e03_config.m

MATLAB 原文件同时完成五件事：
    1. 保存大量静态参数；
    2. 加载 rigidBodyTree；
    3. 修改 world 到 base 的固定关节；
    4. 修改关节限制并计算派生量；
    5. 检查配置完整性。

ROS/Python 版本将其拆为：
    config/e03_config.yaml
        保存用户可编辑的原始参数。

    e03_config.py
        加载 YAML、转换 NumPy 类型、加载 Pinocchio 模型、计算派生量、
        建立 world/base/model 坐标关系并执行完整性检查。

主要 MATLAB -> Python/Pinocchio 替换：
    struct                         -> ConfigNode
    deg2rad                       -> np.deg2rad / YAML 中直接保存 rad
    zeros / ones                  -> np.zeros / np.ones
    trvec2tform + eul2tform       -> pin.SE3 + pin.rpy.rpyToMatrix
    importrobot                   -> load_e03_robot / pin.buildModelFromUrdf
    homeConfiguration             -> pin.neutral(model)
    getTransform                  -> pin.forwardKinematics + frame placement
    replaceJoint(base fixed joint)-> 独立保存 world_M_model 外部固定变换
    PositionLimits               -> model.lowerPositionLimit /
                                    model.upperPositionLimit
    error                         -> ValueError
    warning                       -> warnings.warn

重要设计：
    固定基座 Pinocchio 模型内部仍以其“model/universe”作为根。
    不直接修改第一运动关节的 jointPlacement，而是计算：

        world_M_model = world_M_base * inverse(model_M_base)

    后续世界坐标中的正运动学使用：

        world_M_frame = world_M_model * model_M_frame

    这种做法不会把 6 自由度机械臂错误地扩展为自由漂浮 13 维配置，也不会
    依赖 URDF 中固定 link 被 Pinocchio 合并后的内部实现细节。

兼容目标：
    ROS Melodic / Python 2.7
    ROS Noetic  / Python 3
"""

from __future__ import absolute_import, division, print_function

import math
import os
import warnings

import numpy as np
import pinocchio as pin

try:
    import yaml
except ImportError:
    yaml = None

from .config_node import ConfigNode
from .robot_model import load_e03_robot


def _default_yaml_path():
    """
    返回包内 config/e03_config.yaml 的源码路径。

    文件布局：
        rrt_connect_planner/
        ├── config/e03_config.yaml
        └── src/rrt_connect_planner/e03_config.py
    """
    module_dir = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.abspath(
        os.path.join(module_dir, os.pardir, os.pardir)
    )
    return os.path.join(package_root, "config", "e03_config.yaml")


def load_config_yaml(yaml_path=None):
    """读取 YAML，并递归转换为 ConfigNode。"""
    if yaml is None:
        raise ImportError(
            "PyYAML is not installed. Install the ROS/OS package "
            "providing python-yaml or python3-yaml."
        )

    if yaml_path is None:
        yaml_path = _default_yaml_path()

    yaml_path = os.path.abspath(os.path.expanduser(str(yaml_path)))
    if not os.path.isfile(yaml_path):
        raise IOError(
            "E03 configuration YAML does not exist: {}".format(yaml_path)
        )

    with open(yaml_path, "r") as stream:
        raw = yaml.safe_load(stream)

    if raw is None:
        raise ValueError(
            "E03 configuration YAML is empty: {}".format(yaml_path)
        )

    if not isinstance(raw, dict):
        raise TypeError("The top level of e03_config.yaml must be a map.")

    cfg = ConfigNode.from_mapping(raw)
    cfg.configFile = yaml_path
    return cfg


def _se3_to_matrix(placement):
    """将 pin.SE3 转换为 4×4 NumPy 齐次矩阵。"""
    matrix = np.eye(4, dtype=float)
    matrix[0:3, 0:3] = np.asarray(
        placement.rotation, dtype=float
    )
    matrix[0:3, 3] = np.asarray(
        placement.translation, dtype=float
    ).reshape(3)
    return matrix


def _manual_rpy_to_matrix(rpy):
    """
    兼容旧 Pinocchio 绑定的 RPY 旋转矩阵。

    采用与 MATLAB 原函数完全相同的约定：
        R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    roll = float(rpy[0])
    pitch = float(rpy[1])
    yaw = float(rpy[2])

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

    return np.dot(rotation_z, np.dot(rotation_y, rotation_x))


def pose_from_xyz_rpy(xyz, rpy):
    """
    对应 MATLAB poseFromXYZRPY(xyz,rpy)。

    参数：
        xyz: [x,y,z]，单位 m
        rpy: [roll,pitch,yaw]，单位 rad

    返回：
        pin.SE3

    MATLAB 原式：
        T = trvec2tform(xyz) * eul2tform([yaw,pitch,roll],"ZYX")
    """
    xyz = np.asarray(xyz, dtype=float).reshape(-1)
    rpy = np.asarray(rpy, dtype=float).reshape(-1)

    if xyz.size != 3 or not np.all(np.isfinite(xyz)):
        raise ValueError("xyz must be a finite vector with three values.")

    if rpy.size != 3 or not np.all(np.isfinite(rpy)):
        raise ValueError("rpy must be a finite vector with three values.")

    # Pinocchio 的 rpyToMatrix 使用 [roll,pitch,yaw]，并对应
    # Rz(yaw)*Ry(pitch)*Rx(roll)。旧版本若无该函数则使用等价手写公式。
    try:
        rotation = pin.rpy.rpyToMatrix(rpy)
    except (AttributeError, TypeError):
        rotation = _manual_rpy_to_matrix(rpy)

    return pin.SE3(
        np.asarray(rotation, dtype=float),
        xyz,
    )


def _get_path(root, path):
    current = root
    for part in path.split("."):
        current = getattr(current, part)
    return current


def _set_path(root, path, value):
    parts = path.split(".")
    current = root
    for part in parts[:-1]:
        current = getattr(current, part)
    setattr(current, parts[-1], value)


def _as_float_vector(value, name, length=None):
    vector = np.asarray(value, dtype=float).reshape(-1)

    if length is not None and vector.size != int(length):
        raise ValueError(
            "{} must contain {} values, got {}.".format(
                name, int(length), vector.size
            )
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError("{} contains NaN or Inf.".format(name))

    return vector


def _as_float_matrix(value, name, columns=None, empty_columns=None):
    array = np.asarray(value, dtype=float)

    if array.size == 0:
        if empty_columns is None:
            return np.zeros((0, 0), dtype=float)
        return np.zeros((0, int(empty_columns)), dtype=float)

    if array.ndim == 1:
        array = array.reshape(1, -1)

    if array.ndim != 2:
        raise ValueError("{} must be a matrix.".format(name))

    if columns is not None and array.shape[1] != int(columns):
        raise ValueError(
            "{} must have {} columns, got {}.".format(
                name, int(columns), array.shape[1]
            )
        )

    if not np.all(np.isfinite(array)):
        raise ValueError("{} contains NaN or Inf.".format(name))

    return array


def _is_bool_scalar(value):
    return isinstance(value, (bool, np.bool_))


def _is_positive_integer(value):
    if isinstance(value, (bool, np.bool_)):
        return False

    try:
        number = float(value)
    except (TypeError, ValueError):
        return False

    return (
        np.isfinite(number)
        and number >= 1.0
        and abs(number - round(number)) <= 1.0e-12
    )


def _model_has_joint(model, joint_name):
    if hasattr(model, "existJointName"):
        return bool(model.existJointName(str(joint_name)))

    return str(joint_name) in [str(name) for name in model.names]


def apply_robot_joint_limits(robot, joint_names, q_min, q_max):
    """
    对应 MATLAB applyRobotJointLimits。

    MATLAB 通过替换 rigidBodyJoint 修改 PositionLimits。
    Pinocchio 中直接修改：
        model.lowerPositionLimit
        model.upperPositionLimit

    当前 E03 六个运动关节都是 nq=1 的转动关节。函数仍显式检查 nq，
    防止以后误把球关节或 free-flyer 当作单个标量关节处理。
    """
    joint_names = [str(name) for name in joint_names]
    q_min = _as_float_vector(q_min, "qMin", len(joint_names))
    q_max = _as_float_vector(q_max, "qMax", len(joint_names))

    model = robot.model
    lower = np.asarray(
        model.lowerPositionLimit, dtype=float
    ).reshape(-1).copy()
    upper = np.asarray(
        model.upperPositionLimit, dtype=float
    ).reshape(-1).copy()

    for index, joint_name in enumerate(joint_names):
        if not _model_has_joint(model, joint_name):
            raise ValueError(
                "Pinocchio model does not contain joint '{}'.".format(
                    joint_name
                )
            )

        joint_id = int(model.getJointId(joint_name))
        joint_model = model.joints[joint_id]

        if int(joint_model.nq) != 1:
            raise ValueError(
                "Joint '{}' has nq={}, but the E03 configuration expects "
                "one scalar position per joint.".format(
                    joint_name, int(joint_model.nq)
                )
            )

        if hasattr(joint_model, "idx_q"):
            q_index = int(joint_model.idx_q)
        else:
            q_index = int(model.idx_qs[joint_id])

        lower[q_index] = float(q_min[index])
        upper[q_index] = float(q_max[index])

    # 使用切片原位写回，兼容较旧 Boost.Python/EigenPy 绑定。
    model.lowerPositionLimit[:] = lower
    model.upperPositionLimit[:] = upper

    if hasattr(robot, "refresh_limit_cache"):
        robot.refresh_limit_cache()
    else:
        robot.lower_position_limit = lower.copy()
        robot.upper_position_limit = upper.copy()

    return robot


def refresh_allowed_base_contact_objects(cfg):
    """对应 MATLAB refreshAllowedBaseContactObjects。"""
    allowed_objects = []

    if (
        hasattr(cfg.collision, "useTable")
        and bool(cfg.collision.useTable)
    ):
        allowed_objects.append("table")

    if (
        hasattr(cfg.collision, "usePedestal")
        and bool(cfg.collision.usePedestal)
    ):
        allowed_objects.append("pedestal")

    cfg.collision.allowedBaseContactObjects = allowed_objects

    # 兼容旧碰撞后端只读取单个 body 名称的情况。
    cfg.collision.allowedBaseContactBodyName = "elfin_base_link"

    return cfg


def _normalise_config_types(cfg):
    """
    将 YAML list 转换为后续算法统一使用的一维/二维 NumPy 数组。
    """
    vector_paths = [
        "frames.baseXYZWorld",
        "frames.baseRPYWorld",
        "qMin",
        "qMax",
        "qdMax",
        "qHome",
        "qPlanningStart",
        "positionSafetyMargin",
        "manufacturer.optionalJoint6Limit",
        "ik.weights",
        "ik.positionOnlyWeights",
        "postprocess.smoothingRefinementFactors",
        "visualization.viewAngle",
        "collision.defaultBoxSafetyMargin",
        "environment.table.size",
        "environment.table.xyz",
        "environment.table.rpy",
        "environment.pedestal.size",
        "environment.pedestal.rpy",
        "environment.harvestRegion.size",
        "environment.harvestRegion.xyz",
        "environment.harvestRegion.rpy",
        "environment.harvestRegion.color",
        "environment.harvestRegion.priorCheck.gridSize",
        "environment.harvestRegion.priorCheck.targetRPYWorld",
        "harvest.cropSize",
        "harvest.cropMin",
        "harvest.nominalTargetRPYWorld",
        "harvest.recommendedBaseXYZWorld",
        "harvest.recommendedBaseRPYWorld",
    ]

    for path in vector_paths:
        _set_path(
            cfg,
            path,
            _as_float_vector(_get_path(cfg, path), path),
        )

    cfg.ik.localApproachTiltPairs = _as_float_matrix(
        cfg.ik.localApproachTiltPairs,
        "ik.localApproachTiltPairs",
        columns=2,
    )

    cfg.rrt.guideConfigurations = _as_float_matrix(
        cfg.rrt.guideConfigurations,
        "rrt.guideConfigurations",
        columns=cfg.nq,
        empty_columns=cfg.nq,
    )

    cfg.rrt.startRetractionOffsets = _as_float_matrix(
        cfg.rrt.startRetractionOffsets,
        "rrt.startRetractionOffsets",
        columns=cfg.nq,
    )

    # allowedPairs 是 link 名称，不转换为 float。
    allowed_pairs = []
    for pair in cfg.collision.allowedPairs:
        if len(pair) != 2:
            raise ValueError(
                "Each collision.allowedPairs entry must contain two names."
            )
        allowed_pairs.append([str(pair[0]), str(pair[1])])
    cfg.collision.allowedPairs = allowed_pairs

    # 每个环境盒子转换为统一字段和 NumPy 向量。
    normalised_boxes = []
    for raw_box in cfg.environment.boxes:
        box = raw_box
        box.name = str(box.name)
        box.frame = str(box.frame)
        box.type = str(box.type)
        box.enabled = bool(box.enabled)
        box.rpy = _as_float_vector(
            box.rpy,
            "environment.boxes.{}.rpy".format(box.name),
            3,
        )
        box.safetyMargin = _as_float_vector(
            box.safetyMargin,
            "environment.boxes.{}.safetyMargin".format(box.name),
        )

        if hasattr(box, "size"):
            box.size = _as_float_vector(
                box.size,
                "environment.boxes.{}.size".format(box.name),
                3,
            )

        if hasattr(box, "xyz"):
            box.xyz = _as_float_vector(
                box.xyz,
                "environment.boxes.{}.xyz".format(box.name),
                3,
            )

        normalised_boxes.append(box)

    cfg.environment.boxes = normalised_boxes

    cfg.jointNames = [str(name) for name in cfg.jointNames]
    cfg.collision.allowedBaseContactBodies = [
        str(name)
        for name in cfg.collision.allowedBaseContactBodies
    ]

    return cfg


def _find_environment_box(cfg, box_name):
    for box in cfg.environment.boxes:
        if str(box.name) == str(box_name):
            return box

    raise ValueError(
        "Environment box '{}' does not exist.".format(box_name)
    )


def _refresh_derived_fields(cfg):
    """
    计算 MATLAB 原文件中由其他参数推导出的字段。

    先应用 YAML/函数覆盖，再统一调用本函数，可避免修改 qMin 后忘记同步
    qPlanMin 或 distanceWeight。
    """
    nq = int(cfg.nq)

    cfg.worldName = str(cfg.frames.worldName)
    cfg.frames.worldName = cfg.worldName
    cfg.frames.baseName = str(cfg.baseName)

    cfg.qMin = _as_float_vector(cfg.qMin, "qMin", nq)
    cfg.qMax = _as_float_vector(cfg.qMax, "qMax", nq)
    cfg.qdMax = _as_float_vector(cfg.qdMax, "qdMax", nq)
    cfg.qHome = _as_float_vector(cfg.qHome, "qHome", nq)
    cfg.qPlanningStart = _as_float_vector(
        cfg.qPlanningStart, "qPlanningStart", nq
    )
    cfg.positionSafetyMargin = _as_float_vector(
        cfg.positionSafetyMargin,
        "positionSafetyMargin",
        nq,
    )

    # MATLAB:
    #   qPlanMin = qMin + positionSafetyMargin
    #   qPlanMax = qMax - positionSafetyMargin
    cfg.qPlanMin = cfg.qMin + cfg.positionSafetyMargin
    cfg.qPlanMax = cfg.qMax - cfg.positionSafetyMargin

    # MATLAB:
    #   qdPlanMax = velocitySafetyFactor .* qdMax
    cfg.qdPlanMax = float(cfg.velocitySafetyFactor) * cfg.qdMax

    # MATLAB:
    #   qddSoftMax = qdPlanMax / velocityRampTime
    cfg.qddSoftMax = (
        cfg.qdPlanMax / float(cfg.velocityRampTime)
    )

    # IK 继承全局验收容差。
    cfg.ik.positionTolerance = float(cfg.positionTolerance)
    cfg.ik.orientationTolerance = float(cfg.orientationTolerance)
    cfg.ik.jointTolerance = float(cfg.jointTolerance)

    # 所有 RRT 根共享同一阶段预算和目标候选数量。
    cfg.rrt.timeBudget = float(cfg.planning.rrtTime)
    cfg.rrt.maxGoalCandidates = int(cfg.ik.maxGoalCandidates)

    joint_range = cfg.qPlanMax - cfg.qPlanMin
    cfg.rrt.distanceWeight = 1.0 / np.square(joint_range)

    # 时间参数化输出必须和控制周期一致。
    cfg.trajectory.sampleTime = float(cfg.controlPeriod)

    cfg.environment.mountingMode = str(cfg.mountingMode)
    cfg.collision.usePedestal = (
        str(cfg.mountingMode) == "pedestal"
    )

    # pedestal 使用 base_link 坐标，中心位于安装面后方半个厚度。
    cfg.environment.pedestal.xyz = np.asarray(
        [
            0.0,
            0.0,
            -float(cfg.environment.pedestal.size[2]) / 2.0,
        ],
        dtype=float,
    )

    # 工作台顶面世界高度。
    cfg.environment.table.topZ = (
        float(cfg.environment.table.xyz[2])
        + float(cfg.environment.table.size[2]) / 2.0
    )

    # forbidden_area：由基座位置和 pedestal 尺寸计算。
    forbidden = _find_environment_box(cfg, "forbidden_area")
    rear_depth = float(forbidden.rearDepth)
    rear_width = float(forbidden.rearWidth)
    rear_height = float(forbidden.rearHeight)
    rear_front_clearance = (
        0.5 * float(cfg.environment.pedestal.size[0])
        + float(forbidden.rearExtraClearance)
    )
    rear_front_x = (
        float(cfg.frames.baseXYZWorld[0])
        - rear_front_clearance
    )

    forbidden.size = np.asarray(
        [rear_depth, rear_width, rear_height],
        dtype=float,
    )
    forbidden.xyz = np.asarray(
        [
            rear_front_x - 0.5 * rear_depth,
            float(cfg.frames.baseXYZWorld[1]),
            0.5 * rear_height,
        ],
        dtype=float,
    )

    # 采摘区域派生量。
    cfg.harvest.cropSize = _as_float_vector(
        cfg.harvest.cropSize, "harvest.cropSize", 3
    )
    cfg.harvest.cropMin = _as_float_vector(
        cfg.harvest.cropMin, "harvest.cropMin", 3
    )
    cfg.harvest.cropMax = (
        cfg.harvest.cropMin + cfg.harvest.cropSize
    )

    left_box = _find_environment_box(cfg, "left_box")
    cfg.harvest.toolSurfaceClearance = (
        float(cfg.toolCollision.radius)
        + float(np.max(left_box.safetyMargin))
    )

    cfg.harvest.tcpMin = (
        cfg.harvest.cropMin
        + np.asarray(
            [
                cfg.harvest.toolSurfaceClearance,
                0.0,
                cfg.harvest.toolSurfaceClearance,
            ],
            dtype=float,
        )
    )
    cfg.harvest.tcpMax = cfg.harvest.cropMax.copy()

    cfg.harvest.certifiedConnectedTcpMin = np.asarray(
        [
            0.15,
            0.10,
            float(cfg.harvest.tcpMin[2]),
        ],
        dtype=float,
    )
    cfg.harvest.certifiedConnectedTcpMax = (
        cfg.harvest.tcpMax.copy()
    )

    refresh_allowed_base_contact_objects(cfg)

    return cfg


def _configure_world_base_transform(cfg):
    """
    建立 ROS 世界坐标系与 Pinocchio 模型根坐标系之间的固定变换。

    MATLAB 版本通过 replaceJoint 修改 world->base fixed joint。
    Pinocchio 固定基座版本采用外部变换，不改变 model.nq。
    """
    world_m_base = pose_from_xyz_rpy(
        cfg.frames.baseXYZWorld,
        cfg.frames.baseRPYWorld,
    )

    cfg.frames.worldMBase = world_m_base
    cfg.frames.TWorldBase = _se3_to_matrix(world_m_base)

    if not hasattr(cfg, "robot") or cfg.robot is None:
        # 仅解析参数、不加载 URDF 时，暂时假定 model 根与 base 重合。
        cfg.frames.modelMBase = pin.SE3.Identity()
        cfg.frames.worldMModel = world_m_base
        cfg.frames.modelMWorld = world_m_base.inverse()
        cfg.frames.TModelBase = np.eye(4, dtype=float)
        cfg.frames.TWorldModel = _se3_to_matrix(world_m_base)
        cfg.frames.TModelWorld = _se3_to_matrix(
            world_m_base.inverse()
        )
        return cfg

    robot = cfg.robot
    q_neutral = robot.neutral_configuration()

    if not robot.model.existFrame(str(cfg.baseName)):
        raise ValueError(
            "Pinocchio model does not contain base frame '{}'.".format(
                cfg.baseName
            )
        )

    # 这是未施加外部安装位姿时，base frame 相对 model/universe 的位姿。
    model_m_base = robot.frame_placement(
        q_neutral,
        str(cfg.baseName),
    )

    world_m_model = world_m_base * model_m_base.inverse()
    model_m_world = world_m_model.inverse()

    cfg.frames.modelMBase = model_m_base
    cfg.frames.worldMModel = world_m_model
    cfg.frames.modelMWorld = model_m_world

    cfg.frames.TModelBase = _se3_to_matrix(model_m_base)
    cfg.frames.TWorldModel = _se3_to_matrix(world_m_model)
    cfg.frames.TModelWorld = _se3_to_matrix(model_m_world)

    if hasattr(robot, "set_world_model_placement"):
        robot.set_world_model_placement(world_m_model)
    else:
        robot.world_M_model = world_m_model

    # 验证实际 world->base 是否与请求值一致。
    world_m_base_actual = world_m_model * model_m_base
    mismatch = np.linalg.norm(
        _se3_to_matrix(world_m_base_actual)
        - cfg.frames.TWorldBase,
        ord="fro",
    )

    if mismatch > 1.0e-10:
        raise RuntimeError(
            "Failed to establish world->base transform; "
            "Frobenius error={:.3e}.".format(mismatch)
        )

    return cfg


def validate_config(cfg, validate_robot=True):
    """
    对应 MATLAB validateConfig(cfg)。

    本函数尽量保持原检查合同，同时增加 Pinocchio 模型、关节顺序和 ROS
    环境 frame 的检查。
    """
    nq = int(cfg.nq)

    vector_fields = [
        "qMin",
        "qMax",
        "qdMax",
        "qHome",
        "qPlanningStart",
        "qPlanMin",
        "qPlanMax",
        "qdPlanMax",
        "qddSoftMax",
    ]

    for field_name in vector_fields:
        value = _as_float_vector(
            getattr(cfg, field_name),
            "cfg.{}".format(field_name),
        )

        if value.size != nq:
            raise ValueError(
                "cfg.{} dimension is {}, expected {}.".format(
                    field_name, value.size, nq
                )
            )

    if np.any(cfg.qMin >= cfg.qMax):
        raise ValueError("Every joint must satisfy qMin < qMax.")

    if np.any(cfg.qPlanMin >= cfg.qPlanMax):
        raise ValueError(
            "Position safety margin leaves an empty planning range."
        )

    if (
        np.any(cfg.qHome < cfg.qPlanMin)
        or np.any(cfg.qHome > cfg.qPlanMax)
    ):
        warnings.warn(
            "qHome is outside the safety-limited planning range.",
            RuntimeWarning,
        )

    if float(cfg.collision.maxJointStep) <= 0.0:
        raise ValueError("collision.maxJointStep must be positive.")

    if float(cfg.collision.validationStep) <= 0.0:
        raise ValueError("collision.validationStep must be positive.")

    planning_stage_time = (
        float(cfg.planning.ikTime)
        + float(cfg.planning.rrtTime)
        + float(cfg.planning.postProcessTime)
    )

    if float(cfg.planning.totalTime) >= 30.0:
        raise ValueError(
            "The total online planning budget must be strictly below 30 s."
        )

    if (
        planning_stage_time
        > float(cfg.planning.totalTime)
        + np.finfo(float).eps
    ):
        raise ValueError(
            "IK, RRT and post-processing budgets exceed totalTime."
        )

    if (
        float(cfg.rrt.extendStep) <= 0.0
        or float(cfg.rrt.minimumAdaptiveStep) <= 0.0
        or float(cfg.rrt.minimumAdaptiveStep)
        > float(cfg.rrt.extendStep)
    ):
        raise ValueError(
            "RRT step sizes must satisfy "
            "0 < minimumAdaptiveStep <= extendStep."
        )

    # 保持 MATLAB 原验证公式。localTreeSampleRate 在原文件中未纳入此和。
    guided_probability = (
        float(cfg.rrt.maximumGoalBias)
        + float(cfg.rrt.guideSampleRate)
        + float(cfg.rrt.oppositeTreeSampleRate)
        + float(cfg.rrt.repairSampleRate)
        + float(cfg.rrt.informedSampleRate)
    )

    if guided_probability > 1.0 + 1.0e-12:
        raise ValueError(
            "The sum of guided RRT sampling probabilities exceeds 1."
        )

    if (
        float(cfg.rrt.maximumGoalBias)
        < float(cfg.rrt.goalBias)
        or float(cfg.rrt.maximumGoalBias) > 1.0
    ):
        raise ValueError(
            "maximumGoalBias must lie in [goalBias,1]."
        )

    if not (
        0.0 < float(cfg.rrt.informedCorridorRadius) <= 1.0
    ):
        raise ValueError(
            "informedCorridorRadius must lie in (0,1]."
        )

    if not _is_bool_scalar(cfg.rrt.useDynamicDomain):
        raise ValueError("rrt.useDynamicDomain must be boolean.")

    if (
        float(cfg.rrt.dynamicDomainRadius) <= 0.0
        or float(cfg.rrt.minimumDynamicDomainRadius) <= 0.0
        or float(cfg.rrt.minimumDynamicDomainRadius)
        > float(cfg.rrt.dynamicDomainRadius)
        or float(cfg.rrt.dynamicDomainShrinkFactor) <= 0.0
        or float(cfg.rrt.dynamicDomainShrinkFactor) >= 1.0
    ):
        raise ValueError(
            "Dynamic-domain radii and shrink factor are inconsistent."
        )

    if (
        not _is_bool_scalar(cfg.rrt.useBridgeTest)
        or not _is_positive_integer(cfg.rrt.bridgeTestPeriod)
        or float(cfg.rrt.bridgeTestRadius) <= 0.0
        or not _is_positive_integer(cfg.rrt.bridgeTestAttempts)
    ):
        raise ValueError("Bridge-test parameters are inconsistent.")

    if (
        not _is_positive_integer(
            cfg.rrt.bridgeFailureCooldownThreshold
        )
        or not _is_positive_integer(
            cfg.rrt.bridgeCooldownMultiplier
        )
    ):
        raise ValueError(
            "Bridge-test adaptive cooldown parameters are inconsistent."
        )

    if (
        float(cfg.rrt.directEdgeTimePerGoal) <= 0.0
        or not np.isfinite(
            float(cfg.rrt.directEdgeTimePerGoal)
        )
    ):
        raise ValueError(
            "rrt.directEdgeTimePerGoal must be finite and positive."
        )

    if (
        int(cfg.ik.maxSeedConfigurations) < 1
        or int(cfg.ik.maxAttempts)
        < int(cfg.ik.maxSeedConfigurations)
        or int(cfg.ik.exactPoseSeedCount)
        > int(cfg.ik.maxAttempts)
    ):
        raise ValueError(
            "IK seed count, attempt count and exact-pose count "
            "are inconsistent."
        )

    if not _is_positive_integer(cfg.ik.maxGoalCandidates):
        raise ValueError("ik.maxGoalCandidates must be a positive integer.")

    if (
        not _is_bool_scalar(cfg.ik.useAnalyticalIK)
        or len(str(cfg.ik.analyticalFunctionName).strip()) == 0
        or float(cfg.ik.analyticalTimeFraction) <= 0.0
        or float(cfg.ik.analyticalTimeFraction) >= 1.0
        or not _is_positive_integer(
            cfg.ik.analyticalMaximumTargetVariants
        )
        or not _is_positive_integer(
            cfg.ik.analyticalMaximumSolutionsPerVariant
        )
        or float(cfg.ik.numericReserveTime) <= 0.0
        or float(cfg.ik.numericReserveTime)
        >= float(cfg.planning.ikTime)
        or float(cfg.ik.exactDuplicateTolerance) <= 0.0
    ):
        raise ValueError(
            "Analytical-IK scheduling parameters are inconsistent."
        )

    pinocchio_numeric_values = [
        float(cfg.ik.pinocchioDamping),
        float(cfg.ik.pinocchioIntegrationStep),
        float(cfg.ik.pinocchioMaximumVelocityNorm),
        float(cfg.ik.pinocchioStagnationTolerance),
    ]
    if (
        not np.all(np.isfinite(pinocchio_numeric_values))
        or float(cfg.ik.pinocchioDamping) <= 0.0
        or float(cfg.ik.pinocchioIntegrationStep) <= 0.0
        or float(cfg.ik.pinocchioMaximumVelocityNorm) <= 0.0
        or float(cfg.ik.pinocchioStagnationTolerance) < 0.0
        or not _is_positive_integer(
            cfg.ik.pinocchioStagnationIterations
        )
    ):
        raise ValueError(
            "Pinocchio numerical-IK parameters are inconsistent."
        )

    preferred_change = float(cfg.ik.preferredBaseBranchChange)
    if not (
        np.isfinite(preferred_change)
        and 0.0 < preferred_change < 2.0 * math.pi
    ):
        raise ValueError(
            "ik.preferredBaseBranchChange must lie in (0,2*pi)."
        )

    if not _is_bool_scalar(cfg.ik.allowEquivalentToolRoll):
        raise ValueError(
            "ik.allowEquivalentToolRoll must be boolean."
        )

    required_score_fields = [
        "jointDistance",
        "jointLimit",
        "poseResidual",
        "orientationDeviation",
    ]

    for score_name in required_score_fields:
        if not hasattr(cfg.ik.score, score_name):
            raise ValueError(
                "ik.score is missing '{}'.".format(score_name)
            )

        score_value = float(getattr(cfg.ik.score, score_name))
        if not np.isfinite(score_value) or score_value < 0.0:
            raise ValueError(
                "ik.score.{} must be finite and non-negative.".format(
                    score_name
                )
            )

    if not _is_bool_scalar(cfg.ik.allowAdaptiveApproach):
        raise ValueError(
            "ik.allowAdaptiveApproach must be boolean."
        )

    approach_pairs = np.asarray(
        cfg.ik.localApproachTiltPairs,
        dtype=float,
    )
    if (
        approach_pairs.ndim != 2
        or approach_pairs.shape[1] != 2
        or not np.all(np.isfinite(approach_pairs))
    ):
        raise ValueError(
            "ik.localApproachTiltPairs must be a finite N×2 matrix."
        )

    if (
        float(cfg.rrt.timeBudget)
        > float(cfg.planning.rrtTime)
    ):
        raise ValueError(
            "Internal RRT budget exceeds planning.rrtTime."
        )

    if not (
        0.0
        < float(cfg.planning.quickProbeTimePerGoal)
        < float(cfg.planning.rrtTime)
    ):
        raise ValueError(
            "planning.quickProbeTimePerGoal must lie in (0,rrtTime)."
        )

    postprocess_budgets = np.asarray(
        [
            cfg.postprocess.shortcutTime,
            cfg.postprocess.rawValidationTime,
            cfg.postprocess.smoothingValidationTime,
            cfg.postprocess.finalCollisionTime,
            cfg.postprocess.minimumTailTime,
            cfg.postprocess.minimumShortcutTime,
            cfg.postprocess.minimumSmoothingTime,
        ],
        dtype=float,
    )

    if (
        not np.all(np.isfinite(postprocess_budgets))
        or np.any(postprocess_budgets <= 0.0)
    ):
        raise ValueError(
            "All post-processing time budgets must be finite and positive."
        )

    if (
        abs(
            float(cfg.trajectory.sampleTime)
            - float(cfg.controlPeriod)
        )
        > 1.0e-15
    ):
        raise ValueError(
            "trajectory.sampleTime must equal controlPeriod."
        )

    if (
        float(cfg.trajectory.maximumExecutionTime) <= 0.0
        or float(cfg.trajectory.desiredTime)
        > float(cfg.trajectory.maximumExecutionTime)
        + np.finfo(float).eps
    ):
        raise ValueError(
            "desiredTime cannot exceed maximumExecutionTime."
        )

    if (
        not _is_bool_scalar(
            cfg.trajectory.enforceMaximumExecutionTime
        )
        or not _is_bool_scalar(cfg.trajectory.preferTOPPRA)
        or not _is_bool_scalar(cfg.trajectory.requireTOPPRA)
        or (
            bool(cfg.trajectory.requireTOPPRA)
            and not bool(cfg.trajectory.preferTOPPRA)
        )
    ):
        raise ValueError(
            "TOPPRA/time-optimal trajectory switches are inconsistent."
        )

    refinement = np.asarray(
        cfg.postprocess.smoothingRefinementFactors,
        dtype=float,
    ).reshape(-1)

    if (
        not _is_bool_scalar(cfg.postprocess.requireC2Cubic)
        or float(cfg.postprocess.maximumSmoothedLengthRatio) < 1.0
        or float(cfg.postprocess.nonlocalRepeatTolerance) <= 0.0
        or refinement.size == 0
        or not np.all(np.isfinite(refinement))
        or np.any(refinement <= 0.0)
        or np.any(refinement > 1.0)
        or abs(float(refinement[0]) - 1.0) > 1.0e-15
    ):
        raise ValueError(
            "C2 cubic-spline and anti-wrapping parameters "
            "are inconsistent."
        )

    if validate_robot:
        if not hasattr(cfg, "robot") or cfg.robot is None:
            raise ValueError(
                "validate_robot=True but cfg.robot is not loaded."
            )

        robot = cfg.robot
        neutral = robot.neutral_configuration()

        if neutral.size != nq:
            raise ValueError(
                "Pinocchio model nq={} does not match cfg.nq={}.".format(
                    neutral.size, nq
                )
            )

        required_frames = [
            str(cfg.baseName),
            str(cfg.flangeName),
            str(cfg.eeName),
        ]
        for frame_name in required_frames:
            if not robot.model.existFrame(frame_name):
                raise ValueError(
                    "Robot model does not contain frame '{}'.".format(
                        frame_name
                    )
                )

        for joint_name in cfg.jointNames:
            if not _model_has_joint(robot.model, joint_name):
                raise ValueError(
                    "Robot model does not contain joint '{}'.".format(
                        joint_name
                    )
                )

        model_order = list(robot.joint_names)
        if model_order != list(cfg.jointNames):
            raise ValueError(
                "Pinocchio configuration-joint order {} does not match "
                "cfg.jointNames {}.".format(
                    model_order, list(cfg.jointNames)
                )
            )

        world_m_base_actual = (
            cfg.frames.worldMModel
            * cfg.frames.modelMBase
        )
        transform_error = np.linalg.norm(
            _se3_to_matrix(world_m_base_actual)
            - cfg.frames.TWorldBase,
            ord="fro",
        )
        if transform_error > 1.0e-10:
            raise ValueError(
                "Configured world->base transform mismatch: {:.3e}.".format(
                    transform_error
                )
            )

    if not hasattr(cfg.collision, "useBoxes"):
        raise ValueError("collision.useBoxes is missing.")

    if bool(cfg.collision.useBoxes):
        if (
            not hasattr(cfg.environment, "boxes")
            or len(cfg.environment.boxes) == 0
        ):
            raise ValueError(
                "collision.useBoxes=true but environment.boxes is empty."
            )

        box_names = []
        required_box_fields = [
            "name",
            "size",
            "xyz",
            "rpy",
        ]

        for index, current_box in enumerate(
            cfg.environment.boxes
        ):
            for field_name in required_box_fields:
                if not hasattr(current_box, field_name):
                    raise ValueError(
                        "Environment box {} is missing '{}'.".format(
                            index, field_name
                        )
                    )

            box_name = str(current_box.name).strip()
            if len(box_name) == 0:
                raise ValueError(
                    "Environment box {} has an empty name.".format(index)
                )
            box_names.append(box_name)

            if hasattr(current_box, "enabled"):
                if not _is_bool_scalar(current_box.enabled):
                    raise ValueError(
                        "Box '{}' enabled must be boolean.".format(
                            box_name
                        )
                    )

            size_vector = _as_float_vector(
                current_box.size,
                "box '{}'.size".format(box_name),
                3,
            )
            if np.any(size_vector <= 0.0):
                raise ValueError(
                    "Box '{}' size must contain positive values.".format(
                        box_name
                    )
                )

            _as_float_vector(
                current_box.xyz,
                "box '{}'.xyz".format(box_name),
                3,
            )
            _as_float_vector(
                current_box.rpy,
                "box '{}'.rpy".format(box_name),
                3,
            )

            if hasattr(current_box, "safetyMargin"):
                margin_vector = np.asarray(
                    current_box.safetyMargin,
                    dtype=float,
                ).reshape(-1)
            else:
                margin_vector = np.asarray(
                    cfg.collision.defaultBoxSafetyMargin,
                    dtype=float,
                ).reshape(-1)

            if margin_vector.size == 1:
                margin_vector = np.repeat(margin_vector, 3)

            if (
                margin_vector.size != 3
                or not np.all(np.isfinite(margin_vector))
                or np.any(margin_vector < 0.0)
            ):
                raise ValueError(
                    "Box '{}' safetyMargin must be a finite, "
                    "non-negative scalar or 3-vector.".format(box_name)
                )

        if len(set(box_names)) != len(box_names):
            repeated = sorted(
                set(
                    name
                    for name in box_names
                    if box_names.count(name) > 1
                )
            )
            raise ValueError(
                "Environment box names must be unique; repeated: {}.".format(
                    ", ".join(repeated)
                )
            )

    if str(cfg.collision.backend) not in (
        "pinocchio_hppfcl",
        "pinocchio_coal",
    ):
        raise ValueError(
            "Python version requires collision.backend to be "
            "'pinocchio_hppfcl' or 'pinocchio_coal'."
        )

    return True


def e03_config(
    mounting_mode=None,
    base_xyz_world=None,
    base_rpy_world=None,
    yaml_path=None,
    urdf_path=None,
    overrides=None,
    load_robot_model=True,
    validate=True,
):
    """
    Python 对应函数：
        cfg = e03_config(mountingMode,baseXYZWorld,baseRPYWorld)

    参数：
        mounting_mode:
            "pedestal" 或 "table"。None 时读取 YAML。
        base_xyz_world:
            世界坐标中的基座位置 [x,y,z]。
        base_rpy_world:
            世界坐标中的基座 [roll,pitch,yaw]，单位 rad。
        yaml_path:
            参数文件路径。None 时使用包内 config/e03_config.yaml。
        urdf_path:
            可选 URDF 绝对路径，覆盖 YAML 的 robotModel.urdfPath。
        overrides:
            可选嵌套 dict，在加载 YAML 后递归覆盖。
        load_robot_model:
            False 时只构造参数，不加载 URDF；便于早期配置测试。
        validate:
            是否执行完整性检查。

    返回：
        ConfigNode cfg
    """
    cfg = load_config_yaml(yaml_path)

    # Backward-compatible defaults for older custom YAML files.
    if not hasattr(cfg.robotModel, "useUrdfTcpIfAvailable"):
        cfg.robotModel.useUrdfTcpIfAvailable = True
    if not hasattr(cfg.robotModel, "addVirtualGripperIfMissing"):
        cfg.robotModel.addVirtualGripperIfMissing = True

    if overrides is not None:
        cfg.deep_update(overrides)

    if mounting_mode is not None:
        cfg.mountingMode = str(mounting_mode)

    cfg.mountingMode = str(cfg.mountingMode).lower()
    if cfg.mountingMode not in ("pedestal", "table"):
        raise ValueError(
            "mounting_mode must be 'pedestal' or 'table'."
        )

    if base_xyz_world is not None:
        cfg.frames.baseXYZWorld = base_xyz_world

    if base_rpy_world is not None:
        cfg.frames.baseRPYWorld = base_rpy_world

    if urdf_path is not None:
        cfg.robotModel.urdfPath = str(urdf_path)

    # 对应 MATLAB 对输入的 1×3 有限向量检查。
    cfg.frames.baseXYZWorld = _as_float_vector(
        cfg.frames.baseXYZWorld,
        "baseXYZWorld",
        3,
    )
    cfg.frames.baseRPYWorld = _as_float_vector(
        cfg.frames.baseRPYWorld,
        "baseRPYWorld",
        3,
    )

    cfg = _normalise_config_types(cfg)
    cfg = _refresh_derived_fields(cfg)

    cfg.robot = None

    if load_robot_model:
        cfg.robot = load_e03_robot(
            urdf_path=cfg.robotModel.urdfPath,
            description_package=str(
                cfg.robotModel.descriptionPackage
            ),
            urdf_relative_path=str(
                cfg.robotModel.urdfRelativePath
            ),
            flange_frame_name=str(cfg.flangeName),
            gripper_length=float(
                cfg.robotModel.gripperLength
            ),
            gripper_width=float(
                cfg.robotModel.gripperWidth
            ),
            gripper_height=float(
                cfg.robotModel.gripperHeight
            ),
            gripper_body_frame_name=str(
                cfg.robotModel.gripperBodyFrameName
            ),
            tcp_frame_name=str(cfg.eeName),
            use_urdf_tcp_if_available=bool(
                cfg.robotModel.useUrdfTcpIfAvailable
            ),
            add_virtual_gripper_if_missing=bool(
                cfg.robotModel.addVirtualGripperIfMissing
            ),
            load_visual_model=bool(
                cfg.robotModel.loadVisualModel
            ),
            load_collision_model=bool(
                cfg.robotModel.loadCollisionModel
            ),
            add_all_collision_pairs=bool(
                cfg.robotModel.addAllCollisionPairs
            ),
            verbose=False,
        )

        apply_robot_joint_limits(
            cfg.robot,
            cfg.jointNames,
            cfg.qMin,
            cfg.qMax,
        )

    _configure_world_base_transform(cfg)

    if validate:
        validate_config(
            cfg,
            validate_robot=bool(load_robot_model),
        )

    return cfg


def config_summary(cfg):
    """
    返回适合终端/日志输出的简洁摘要，不包含不可序列化的 Pinocchio 对象。
    """
    return {
        "version": str(cfg.version),
        "mountingMode": str(cfg.mountingMode),
        "worldName": str(cfg.worldName),
        "baseName": str(cfg.baseName),
        "flangeName": str(cfg.flangeName),
        "eeName": str(cfg.eeName),
        "nq": int(cfg.nq),
        "jointNames": list(cfg.jointNames),
        "baseXYZWorld": cfg.frames.baseXYZWorld.tolist(),
        "baseRPYWorld": cfg.frames.baseRPYWorld.tolist(),
        "qPlanMin": cfg.qPlanMin.tolist(),
        "qPlanMax": cfg.qPlanMax.tolist(),
        "qdPlanMax": cfg.qdPlanMax.tolist(),
        "qddSoftMax": cfg.qddSoftMax.tolist(),
        "rrtMaxIterations": int(cfg.rrt.maxIterations),
        "rrtTimeBudget": float(cfg.rrt.timeBudget),
        "collisionBackend": str(cfg.collision.backend),
        "environmentBoxes": [
            str(box.name)
            for box in cfg.environment.boxes
            if bool(box.enabled)
        ],
    }


# 与 MATLAB 辅助函数名称相近的兼容别名。
poseFromXYZRPY = pose_from_xyz_rpy
validateConfig = validate_config
applyRobotJointLimits = apply_robot_joint_limits
refreshAllowedBaseContactObjects = refresh_allowed_base_contact_objects
