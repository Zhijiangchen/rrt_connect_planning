#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E03 正运动学统一接口。

对应 MATLAB 文件：
    au_i5_fk.m

虽然 MATLAB 函数名仍为 au_i5_fk，但当前机器人模型和配置实际为
Han's Robot E03/Elfin3。为兼容后续已存在的调用，本模块同时提供：

    e03_fk(cfg, q)       推荐的新名称
    au_i5_fk(cfg, q)     兼容原 MATLAB 名称

输入：
    cfg:
        e03_config() 返回的配置，必须已经 load_robot_model=True。
    q:
        长度 nq 的关节角，单位 rad。Python 统一使用 shape=(nq,)。

输出 result：
    q
    worldName, baseName, eeName
    TWorldBase, TBaseTCP, TWorldTCP
    positionWorld, rpyWorld
    positionBase, rpyBase
    compositionError

坐标约定：
    world_M_tcp = world_M_base * base_M_tcp

与 MATLAB 的差异：
    MATLAB rigidBodyTree 已通过 replaceJoint 把安装位姿写进树中；
    Pinocchio 固定基座模型保留原 URDF 树，并由 RobotModelBundle 的
    world_M_model 保存外部安装变换。
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .config_node import ConfigNode
from .kinematics_utils import (
    as_vector,
    rotation_to_rpy,
    se3_to_matrix,
)


def e03_fk(cfg, q):
    """
    计算 E03 TCP 在 base 和 world 坐标系中的位姿。

    参数：
        cfg:
            e03_config(load_robot_model=True) 的返回值。
        q:
            nq 个关节角，单位 rad。

    返回：
        ConfigNode，可继续使用 MATLAB 风格字段访问：
            result.TWorldTCP
            result.positionWorld
    """
    if not hasattr(cfg, "robot") or cfg.robot is None:
        raise ValueError(
            "cfg.robot is not loaded. Call "
            "e03_config(load_robot_model=True)."
        )

    q = as_vector(q, "q", int(cfg.nq))

    robot = cfg.robot
    model = robot.model

    if int(model.nq) != int(cfg.nq):
        raise ValueError(
            "Pinocchio model.nq={} does not match cfg.nq={}.".format(
                model.nq, cfg.nq
            )
        )

    base_name = str(cfg.baseName)
    ee_name = str(cfg.eeName)

    if not model.existFrame(base_name):
        raise ValueError(
            "Base frame '{}' does not exist in the Pinocchio model.".format(
                base_name
            )
        )

    if not model.existFrame(ee_name):
        raise ValueError(
            "End-effector frame '{}' does not exist in the "
            "Pinocchio model.".format(ee_name)
        )

    # Pinocchio 内部 model/universe 坐标中的位姿。
    model_m_base = robot.frame_placement(q, base_name)
    model_m_tcp = robot.frame_placement(q, ee_name)

    # 相对位姿：
    #     base_M_tcp = inverse(model_M_base) * model_M_tcp
    base_m_tcp = model_m_base.inverse() * model_m_tcp

    # ROS 世界坐标中的位姿：
    #     world_M_frame = world_M_model * model_M_frame
    world_m_base = robot.world_M_model * model_m_base
    world_m_tcp = robot.world_M_model * model_m_tcp

    t_world_base = se3_to_matrix(world_m_base)
    t_base_tcp = se3_to_matrix(base_m_tcp)
    t_world_tcp = se3_to_matrix(world_m_tcp)

    composition_error = float(
        np.linalg.norm(
            t_world_tcp - np.dot(t_world_base, t_base_tcp),
            ord="fro",
        )
    )

    if composition_error > 1.0e-9:
        raise RuntimeError(
            "world_M_tcp and world_M_base*base_M_tcp are inconsistent; "
            "composition error is {:.3e}.".format(composition_error)
        )

    result = ConfigNode()
    result.q = q.copy()

    # Pinocchio 的内部根通常称 model/universe；ROS 外部根由 cfg.worldName
    # 表示。这里保持原 MATLAB result 字段。
    result.worldName = str(cfg.worldName)
    result.baseName = base_name
    result.eeName = ee_name

    result.TWorldBase = t_world_base
    result.TBaseTCP = t_base_tcp
    result.TWorldTCP = t_world_tcp

    result.positionWorld = t_world_tcp[0:3, 3].copy()
    result.rpyWorld = rotation_to_rpy(
        t_world_tcp[0:3, 0:3]
    )

    result.positionBase = t_base_tcp[0:3, 3].copy()
    result.rpyBase = rotation_to_rpy(
        t_base_tcp[0:3, 0:3]
    )

    result.compositionError = composition_error
    return result


def au_i5_fk(cfg, q):
    """
    兼容原 MATLAB 名称。

    新代码推荐使用：
        e03_fk(cfg, q)
    """
    return e03_fk(cfg, q)
