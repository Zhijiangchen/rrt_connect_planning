#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pinocchio / HPP-FCL 碰撞模块公共兼容工具。

本文件不对应单独的 MATLAB 文件，而是供以下 Python 版本共用：

    obstacle_create.m
        -> obstacle_environment.py

    collision_backend_check.m
        -> collision_backend.py

兼容目标：
    ROS Melodic：Pinocchio 2.x + hppfcl
    ROS Noetic ：Pinocchio 2.x + hppfcl
    新版环境   ：Pinocchio 3.x + coal

Pinocchio 的碰撞流程：

    GeometryModel
        保存碰撞几何和需要检测的 CollisionPair。

    GeometryData
        保存当前构型下的几何位姿、碰撞结果和距离结果。

    updateGeometryPlacements(...)
        根据机器人关节构型更新全部几何体位姿。

    computeCollision(...)
        检查一个碰撞对。

    computeDistance(...)
        计算一个碰撞对的最小距离。
"""

from __future__ import absolute_import, division, print_function

import copy

import numpy as np
import pinocchio as pin

try:
    import hppfcl as collision_lib
except ImportError:
    try:
        import coal as collision_lib
    except ImportError:
        collision_lib = None


def require_collision_library():
    """确认 HPP-FCL/Coal Python 绑定可用。"""
    if collision_lib is None:
        raise ImportError(
            "Neither hppfcl nor coal can be imported. "
            "Install the Pinocchio collision Python bindings."
        )
    return collision_lib


def clone_geometry_model(geometry_model):
    """
    深拷贝 GeometryModel，避免 obstacle_create 多次调用时不断向原始
    robot.collision_model 重复添加环境几何和碰撞对。
    """
    if geometry_model is None:
        raise ValueError("robot.collision_model is None.")

    if hasattr(geometry_model, "clone"):
        try:
            return geometry_model.clone()
        except Exception:
            pass

    try:
        return pin.GeometryModel(geometry_model)
    except Exception:
        return copy.deepcopy(geometry_model)


def clear_collision_pairs(geometry_model):
    """清除 GeometryModel 中原有碰撞对。"""
    if hasattr(geometry_model, "removeAllCollisionPairs"):
        geometry_model.removeAllCollisionPairs()
        return

    # 极旧绑定的兼容分支。
    try:
        geometry_model.collisionPairs.clear()
    except Exception:
        raise RuntimeError(
            "The installed Pinocchio binding cannot clear "
            "GeometryModel.collisionPairs."
        )


def geometry_parent_joint(geometry_object):
    """兼容 parentJoint / parent_joint 字段名称。"""
    if hasattr(geometry_object, "parentJoint"):
        return int(geometry_object.parentJoint)
    if hasattr(geometry_object, "parent_joint"):
        return int(geometry_object.parent_joint)
    raise AttributeError("GeometryObject has no parent-joint field.")


def geometry_parent_frame(geometry_object):
    """兼容 parentFrame / parent_frame 字段名称。"""
    if hasattr(geometry_object, "parentFrame"):
        return int(geometry_object.parentFrame)
    if hasattr(geometry_object, "parent_frame"):
        return int(geometry_object.parent_frame)
    return 0


def frame_parent_joint(frame):
    """兼容 Frame.parentJoint / Frame.parent。"""
    if hasattr(frame, "parentJoint"):
        return int(frame.parentJoint)
    return int(frame.parent)


def geometry_owner_name(model, geometry_object):
    """
    返回碰撞几何所属的机器人 link/frame 名称。

    URDF 解析得到的 GeometryObject 通常保存 parentFrame。动态添加的夹爪
    几何也在 robot_model.py 中显式设置了 parentFrame。
    """
    frame_id = geometry_parent_frame(geometry_object)

    if 0 <= frame_id < len(model.frames):
        frame_name = str(model.frames[frame_id].name)
        if frame_name and frame_name not in ("universe", "world"):
            return frame_name

    joint_id = geometry_parent_joint(geometry_object)
    if 0 <= joint_id < len(model.names):
        return str(model.names[joint_id])

    return str(geometry_object.name)


def make_geometry_object(
    name,
    parent_joint_id,
    parent_frame_id,
    placement,
    geometry,
):
    """
    创建 GeometryObject，兼容 Pinocchio 2.x/3.x 的构造参数顺序。

    placement 必须表示几何体相对于 parent_joint 的位姿。
    """
    constructors = [
        lambda: pin.GeometryObject(
            name,
            int(parent_joint_id),
            placement,
            geometry,
        ),
        lambda: pin.GeometryObject(
            name,
            int(parent_joint_id),
            geometry,
            placement,
        ),
        lambda: pin.GeometryObject(
            name,
            int(parent_frame_id),
            int(parent_joint_id),
            geometry,
            placement,
        ),
    ]

    last_error = None
    geometry_object = None

    for constructor in constructors:
        try:
            geometry_object = constructor()
            break
        except Exception as exc:
            last_error = exc

    if geometry_object is None:
        raise TypeError(
            "Unable to construct Pinocchio GeometryObject: {}".format(
                last_error
            )
        )

    try:
        geometry_object.parentFrame = int(parent_frame_id)
    except Exception:
        try:
            geometry_object.parent_frame = int(parent_frame_id)
        except Exception:
            pass

    return geometry_object


def collision_pair_indices(collision_pair):
    """读取 CollisionPair 的两个 GeometryObject 索引。"""
    return int(collision_pair.first), int(collision_pair.second)


def add_collision_pair(geometry_model, first, second):
    """
    添加一个碰撞对并返回其 pair id。

    GeometryModel.addCollisionPair 会自动避免重复，因此添加后使用
    findCollisionPair 获取真实索引。
    """
    pair = pin.CollisionPair(int(first), int(second))
    geometry_model.addCollisionPair(pair)

    if hasattr(geometry_model, "findCollisionPair"):
        return int(geometry_model.findCollisionPair(pair))

    for pair_id, current in enumerate(geometry_model.collisionPairs):
        current_first, current_second = collision_pair_indices(current)
        if (
            current_first == int(first)
            and current_second == int(second)
        ) or (
            current_first == int(second)
            and current_second == int(first)
        ):
            return int(pair_id)

    raise RuntimeError("Collision pair was not added correctly.")


def update_geometry_placements(
    model,
    data,
    geometry_model,
    geometry_data,
    q,
):
    """
    更新机器人和环境碰撞几何在 Pinocchio model/universe 中的位姿。
    """
    q = np.asarray(q, dtype=float).reshape(-1)

    try:
        pin.updateGeometryPlacements(
            model,
            data,
            geometry_model,
            geometry_data,
            q,
        )
    except TypeError:
        pin.forwardKinematics(model, data, q)
        pin.updateGeometryPlacements(
            model,
            data,
            geometry_model,
            geometry_data,
        )


def collision_result_is_collision(collision_result):
    """兼容 CollisionResult.isCollision() 的不同绑定形式。"""
    if hasattr(collision_result, "isCollision"):
        return bool(collision_result.isCollision())

    if hasattr(collision_result, "numContacts"):
        return int(collision_result.numContacts()) > 0

    raise AttributeError(
        "CollisionResult has no isCollision/numContacts interface."
    )


def compute_pair_collision(geometry_model, geometry_data, pair_id):
    """计算单个碰撞对并返回 bool。"""
    status = pin.computeCollision(
        geometry_model,
        geometry_data,
        int(pair_id),
    )

    try:
        result = geometry_data.collisionResults[int(pair_id)]
        return collision_result_is_collision(result)
    except Exception:
        return bool(status)


def distance_result_value(distance_result):
    """
    读取 HPP-FCL/Coal DistanceResult 中的最小距离。

    碰撞状态由 computeCollision 单独判断；如果底层在穿透时返回负值，
    上层会把已碰撞对的距离统一置为 0。
    """
    if hasattr(distance_result, "min_distance"):
        return float(distance_result.min_distance)

    if hasattr(distance_result, "minDistance"):
        return float(distance_result.minDistance)

    raise AttributeError(
        "DistanceResult has no min_distance/minDistance field."
    )


def compute_pair_distance(geometry_model, geometry_data, pair_id):
    """计算单个碰撞对的最小距离。"""
    result = pin.computeDistance(
        geometry_model,
        geometry_data,
        int(pair_id),
    )

    try:
        result = geometry_data.distanceResults[int(pair_id)]
    except Exception:
        pass

    value = distance_result_value(result)
    if not np.isfinite(value):
        return float("inf")

    return max(0.0, float(value))


def stable_unique_strings(values):
    """保持输入顺序的字符串去重。"""
    output = []
    seen = set()

    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        output.append(text)

    return output


def canonical_name_pair(name_a, name_b):
    """构造与顺序无关的名称对。"""
    pair = sorted([str(name_a), str(name_b)])
    return pair[0], pair[1]
