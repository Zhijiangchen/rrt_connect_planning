#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
世界 TCP 目标的快速几何工作空间必要条件检查。

对应 MATLAB：
    check_goal_workspace.m

几何合同：
    1. 输入是 world 坐标中的 TCP 完整位姿；
    2. 使用固定 flange->TCP 变换反推出制造商法兰/P 点目标；
    3. 制造商工作空间近似为：外球减去同轴内部圆柱；
    4. 再把 flange->TCP 工具线段按 toolCollision.radius 膨胀，
       与所有环境长方体执行线段-AABB 相交检查；
    5. 通过只表示“几何上可能”，不保证存在精确 IK，也不保证
       关节限位、自碰撞和整臂环境碰撞可行。

本模块刻意不依赖 Pinocchio 类型本身。只要求 cfg.robot 提供：
    frame_placement(q, frame_name)
    world_frame_placement(q, frame_name)

这样线段-AABB 核心可以在普通 NumPy 单元测试中验证。
"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .config_node import ConfigNode


def _as_transform(value, name):
    """把 4x4 数组或带 rotation/translation 的 SE3 类对象转为矩阵。"""
    if isinstance(value, np.ndarray):
        matrix = np.asarray(value, dtype=float)
    elif hasattr(value, "rotation") and hasattr(value, "translation"):
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = np.asarray(value.rotation, dtype=float).reshape(3, 3)
        matrix[:3, 3] = np.asarray(value.translation, dtype=float).reshape(3)
    else:
        matrix = np.asarray(value, dtype=float)

    if matrix.shape != (4, 4):
        raise ValueError("{} must have shape (4,4).".format(name))
    if not np.all(np.isfinite(matrix)):
        raise ValueError("{} contains NaN or Inf.".format(name))
    if np.linalg.norm(matrix[3, :] - np.asarray([0.0, 0.0, 0.0, 1.0])) > 1.0e-9:
        raise ValueError("{} has an invalid homogeneous last row.".format(name))
    return matrix


def _relative_frame_transform(robot, q, parent_name, child_name):
    """返回 parent_M_child。"""
    model_m_parent = _as_transform(
        robot.frame_placement(q, str(parent_name)),
        "model_M_{}".format(parent_name),
    )
    model_m_child = _as_transform(
        robot.frame_placement(q, str(child_name)),
        "model_M_{}".format(child_name),
    )
    return np.dot(np.linalg.inv(model_m_parent), model_m_child)


def _world_frame_transform(robot, q, frame_name):
    return _as_transform(
        robot.world_frame_placement(q, str(frame_name)),
        "world_M_{}".format(frame_name),
    )


def _environment_transform(environment_object):
    for field in ("TWorldObject", "Pose", "worldPose"):
        if hasattr(environment_object, field):
            return _as_transform(getattr(environment_object, field), field)
        if isinstance(environment_object, dict) and field in environment_object:
            return _as_transform(environment_object[field], field)

    placement = None
    if hasattr(environment_object, "worldPlacement"):
        placement = environment_object.worldPlacement
    elif isinstance(environment_object, dict):
        placement = environment_object.get("worldPlacement")
    if placement is not None:
        return _as_transform(placement, "worldPlacement")

    raise ValueError("Environment object has no world transform field.")


def _environment_size(environment_object):
    for field in ("planningSize", "physicalSize", "size"):
        if hasattr(environment_object, field):
            value = getattr(environment_object, field)
        elif isinstance(environment_object, dict) and field in environment_object:
            value = environment_object[field]
        else:
            continue
        vector = np.asarray(value, dtype=float).reshape(-1)
        if vector.size == 3 and np.all(np.isfinite(vector)) and np.all(vector > 0.0):
            return vector

    xyz_fields = []
    for field in ("X", "Y", "Z"):
        if hasattr(environment_object, field):
            xyz_fields.append(getattr(environment_object, field))
        elif isinstance(environment_object, dict) and field in environment_object:
            xyz_fields.append(environment_object[field])
    if len(xyz_fields) == 3:
        vector = np.asarray(xyz_fields, dtype=float).reshape(3)
        if np.all(np.isfinite(vector)) and np.all(vector > 0.0):
            return vector

    raise ValueError("Environment box has no valid size field.")


def _environment_name(obstacle, environment_object, object_index):
    if hasattr(environment_object, "name"):
        name = str(environment_object.name)
        if name:
            return name
    if isinstance(environment_object, dict) and environment_object.get("name"):
        return str(environment_object["name"])

    fixed = getattr(obstacle, "fixed", None)
    metadata = getattr(fixed, "metadata", None) if fixed is not None else None
    if metadata is not None and object_index < len(metadata):
        item = metadata[object_index]
        if hasattr(item, "name"):
            return str(item.name)
        if isinstance(item, dict) and item.get("name"):
            return str(item["name"])

    return "environment_object_{}".format(object_index + 1)


def transform_segment_to_object(point0_world, point1_world, world_m_object):
    """对应 MATLAB transformSegmentToObject。"""
    point0_world = np.asarray(point0_world, dtype=float).reshape(3)
    point1_world = np.asarray(point1_world, dtype=float).reshape(3)
    world_m_object = _as_transform(world_m_object, "world_M_object")
    object_m_world = np.linalg.inv(world_m_object)

    points_h = np.vstack(
        (
            np.column_stack((point0_world, point1_world)),
            np.ones((1, 2), dtype=float),
        )
    )
    points_object = np.dot(object_m_world, points_h)
    return points_object[:3, :].T


def segment_intersects_box(point0, point1, half_size):
    """
    线段与以原点为中心的轴对齐盒相交判定。

    使用 slab 算法，参数 t 限制在 [0,1]，与 MATLAB 原函数完全一致。
    """
    point0 = np.asarray(point0, dtype=float).reshape(3)
    point1 = np.asarray(point1, dtype=float).reshape(3)
    half_size = np.asarray(half_size, dtype=float).reshape(3)

    if not (
        np.all(np.isfinite(point0))
        and np.all(np.isfinite(point1))
        and np.all(np.isfinite(half_size))
        and np.all(half_size >= 0.0)
    ):
        raise ValueError("segment and half_size must be finite; half_size must be non-negative.")

    direction = point1 - point0
    t_minimum = 0.0
    t_maximum = 1.0

    for axis_index in range(3):
        if abs(float(direction[axis_index])) < 1.0e-12:
            if abs(float(point0[axis_index])) > float(half_size[axis_index]):
                return False
            continue

        t1 = (-half_size[axis_index] - point0[axis_index]) / direction[axis_index]
        t2 = (half_size[axis_index] - point0[axis_index]) / direction[axis_index]
        t_near = min(float(t1), float(t2))
        t_far = max(float(t1), float(t2))
        t_minimum = max(t_minimum, t_near)
        t_maximum = min(t_maximum, t_far)
        if t_minimum > t_maximum:
            return False

    return True


def check_goal_workspace(cfg, obstacle, target_world_tcp):
    """
    快速检查世界 TCP 目标是否通过制造商几何包络和工具段环境检查。

    返回 ConfigNode，字段与 MATLAB report 保持一致：
        accepted, reason, classification,
        TWorldFlangeGoal, TFlangeTCP,
        workspaceCenterWorld, flangePositionWorkspace,
        sphericalRadius, cylindricalRadius,
        outerRadius, innerCylinderRadius, toolObstacleName
    """
    target_world_tcp = _as_transform(target_world_tcp, "TWorldTCPGoal")

    if not hasattr(cfg, "robot") or cfg.robot is None:
        raise ValueError("cfg.robot is required for check_goal_workspace.")

    q_home = np.asarray(cfg.qHome, dtype=float).reshape(-1)
    flange_m_tcp = _relative_frame_transform(
        cfg.robot,
        q_home,
        cfg.flangeName,
        cfg.eeName,
    )
    world_m_flange_goal = np.dot(target_world_tcp, np.linalg.inv(flange_m_tcp))

    world_m_center = _world_frame_transform(
        cfg.robot,
        q_home,
        cfg.manufacturer.workspaceCenterBody,
    )

    world_m_workspace = _as_transform(cfg.frames.TWorldBase, "cfg.frames.TWorldBase").copy()
    world_m_workspace[:3, 3] = world_m_center[:3, 3]
    workspace_m_flange = np.dot(np.linalg.inv(world_m_workspace), world_m_flange_goal)

    flange_workspace = workspace_m_flange[:3, 3].copy()
    spherical_radius = float(np.linalg.norm(flange_workspace))
    cylindrical_radius = float(np.linalg.norm(flange_workspace[:2]))
    outer_radius = float(cfg.manufacturer.maximumReach)
    inner_radius = float(cfg.manufacturer.workspaceInnerCylinderRadius)
    tolerance = 1.0e-9

    if not (
        np.isfinite(outer_radius)
        and np.isfinite(inner_radius)
        and outer_radius > 0.0
        and inner_radius >= 0.0
        and inner_radius < outer_radius
    ):
        raise ValueError("Manufacturer workspace radii are invalid.")

    report = ConfigNode()
    report.accepted = False
    report.reason = ""
    report.classification = "geometrically_unreachable"
    report.TWorldFlangeGoal = world_m_flange_goal.copy()
    report.TFlangeTCP = flange_m_tcp.copy()
    report.workspaceCenterWorld = world_m_center[:3, 3].copy()
    report.flangePositionWorkspace = flange_workspace.copy()
    report.sphericalRadius = spherical_radius
    report.cylindricalRadius = cylindrical_radius
    report.outerRadius = outer_radius
    report.innerCylinderRadius = inner_radius
    report.toolObstacleName = ""

    if spherical_radius > outer_radius + tolerance:
        report.reason = "outside_manufacturer_outer_sphere"
        return report

    if cylindrical_radius < inner_radius - tolerance:
        report.reason = "inside_manufacturer_excluded_cylinder"
        return report

    flange_world = world_m_flange_goal[:3, 3].copy()
    tcp_world = target_world_tcp[:3, 3].copy()
    tool_radius = float(cfg.toolCollision.radius)
    if not np.isfinite(tool_radius) or tool_radius < 0.0:
        raise ValueError("cfg.toolCollision.radius must be finite and non-negative.")

    check_environment = bool(getattr(obstacle, "checkEnvironment", False))
    environment = getattr(obstacle, "env", [])

    if check_environment and environment is not None:
        for object_index, environment_object in enumerate(environment):
            try:
                world_m_object = _environment_transform(environment_object)
                box_size = _environment_size(environment_object)
            except (TypeError, ValueError, AttributeError):
                # MATLAB 原函数只处理 collisionBox。Python 环境未来可能包含
                # 非盒几何，因此无法解析为盒时按“不属于本快速检查”跳过。
                continue

            segment_object = transform_segment_to_object(
                flange_world,
                tcp_world,
                world_m_object,
            )
            half_size = 0.5 * box_size + tool_radius

            if segment_intersects_box(segment_object[0, :], segment_object[1, :], half_size):
                report.reason = "goal_tool_inside_environment_obstacle"
                report.toolObstacleName = _environment_name(
                    obstacle,
                    environment_object,
                    object_index,
                )
                return report

    report.accepted = True
    report.reason = "inside_geometric_candidate_workspace"
    report.classification = "geometrically_possible_requires_exact_ik"
    return report


checkGoalWorkspace = check_goal_workspace
