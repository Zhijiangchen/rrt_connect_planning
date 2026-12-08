#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运动学公共数学工具。

本模块供 forward_kinematics.py 和 inverse_kinematics.py 共用，避免在
多个 MATLAB 文件的 Python 版本中重复实现坐标变换、RPY 转换和旋转误差。

坐标约定：
    R = Rz(yaw) * Ry(pitch) * Rx(roll)

RPY 向量顺序：
    [roll, pitch, yaw]

Pinocchio 的 Motion 6 维向量顺序：
    [linear_x, linear_y, linear_z,
     angular_x, angular_y, angular_z]
"""

from __future__ import absolute_import, division, print_function

import math

import numpy as np
import pinocchio as pin


def as_vector(value, name, length=None):
    """将输入转换为有限的一维 float NumPy 数组。"""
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


def se3_to_matrix(placement):
    """将 pin.SE3 转换为 4×4 齐次矩阵。"""
    if not isinstance(placement, pin.SE3):
        raise TypeError("placement must be pin.SE3.")

    matrix = np.eye(4, dtype=float)
    matrix[0:3, 0:3] = np.asarray(
        placement.rotation, dtype=float
    ).reshape(3, 3)
    matrix[0:3, 3] = np.asarray(
        placement.translation, dtype=float
    ).reshape(3)
    return matrix


def validate_homogeneous_transform(matrix, name="transform"):
    """
    检查 4×4 齐次变换。

    对应 MATLAB validateHomogeneousTransform(T)：
        - 最后一行必须为 [0,0,0,1]；
        - 旋转矩阵必须正交；
        - det(R) 必须为正。
    """
    transform = np.asarray(matrix, dtype=float)

    if transform.shape != (4, 4):
        raise ValueError(
            "{} must have shape (4,4), got {}.".format(
                name, transform.shape
            )
        )

    if not np.all(np.isfinite(transform)):
        raise ValueError("{} contains NaN or Inf.".format(name))

    if np.linalg.norm(
        transform[3, :] - np.asarray([0.0, 0.0, 0.0, 1.0]),
        ord=np.inf,
    ) > 1.0e-10:
        raise ValueError(
            "{} last row must be [0,0,0,1].".format(name)
        )

    rotation = transform[0:3, 0:3]
    orthogonality_error = np.linalg.norm(
        np.dot(rotation.T, rotation) - np.eye(3),
        ord="fro",
    )

    determinant = float(np.linalg.det(rotation))
    if orthogonality_error > 1.0e-8 or determinant <= 0.0:
        raise ValueError(
            "{} rotation is invalid: orthogonality_error={:.3e}, "
            "det={:.9f}.".format(
                name, orthogonality_error, determinant
            )
        )

    return transform.copy()


def matrix_to_se3(matrix, name="transform"):
    """将经过检查的 4×4 矩阵转换为 pin.SE3。"""
    transform = validate_homogeneous_transform(matrix, name)
    return pin.SE3(
        transform[0:3, 0:3].copy(),
        transform[0:3, 3].copy(),
    )


def rpy_to_rotation(rpy):
    """
    将 [roll,pitch,yaw] 转换为旋转矩阵。

    采用：
        R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    rpy = as_vector(rpy, "rpy", 3)

    try:
        return np.asarray(
            pin.rpy.rpyToMatrix(rpy),
            dtype=float,
        ).reshape(3, 3)
    except (AttributeError, TypeError):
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

        return np.dot(
            rotation_z,
            np.dot(rotation_y, rotation_x),
        )


def rotation_to_rpy(rotation_matrix):
    """
    对应 MATLAB rotationToRPY(rotationMatrix)。

    MATLAB：
        rotm2eul(R,"ZYX") -> [yaw,pitch,roll]

    本函数返回：
        [roll,pitch,yaw]
    """
    rotation = np.asarray(
        rotation_matrix, dtype=float
    ).reshape(3, 3)

    if not np.all(np.isfinite(rotation)):
        raise ValueError("rotation_matrix contains NaN or Inf.")

    try:
        rpy = pin.rpy.matrixToRpy(rotation)
        return np.asarray(rpy, dtype=float).reshape(3)
    except (AttributeError, TypeError):
        # ZYX 欧拉角。该实现与 Rz(yaw)*Ry(pitch)*Rx(roll) 配套。
        horizontal = math.sqrt(
            float(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
        )
        singular = horizontal < 1.0e-12

        if not singular:
            roll = math.atan2(
                float(rotation[2, 1]),
                float(rotation[2, 2]),
            )
            pitch = math.atan2(
                -float(rotation[2, 0]),
                horizontal,
            )
            yaw = math.atan2(
                float(rotation[1, 0]),
                float(rotation[0, 0]),
            )
        else:
            roll = math.atan2(
                -float(rotation[1, 2]),
                float(rotation[1, 1]),
            )
            pitch = math.atan2(
                -float(rotation[2, 0]),
                horizontal,
            )
            yaw = 0.0

        return np.asarray(
            [roll, pitch, yaw],
            dtype=float,
        )


def pose_matrix_from_xyz_rpy(xyz, rpy):
    """根据世界位置和 [roll,pitch,yaw] 构造 4×4 位姿。"""
    xyz = as_vector(xyz, "xyz", 3)
    matrix = np.eye(4, dtype=float)
    matrix[0:3, 0:3] = rpy_to_rotation(rpy)
    matrix[0:3, 3] = xyz
    return matrix


def rotation_angle_error(desired_rotation, actual_rotation):
    """
    返回两个旋转矩阵之间的最小旋转角，单位 rad。

    对应 MATLAB rotationAngleError：
        R_rel = R_desired.' * R_actual
        angle = acos(clamp((trace(R_rel)-1)/2))
    """
    desired = np.asarray(
        desired_rotation, dtype=float
    ).reshape(3, 3)
    actual = np.asarray(
        actual_rotation, dtype=float
    ).reshape(3, 3)

    relative = np.dot(desired.T, actual)
    cosine_value = (float(np.trace(relative)) - 1.0) / 2.0
    cosine_value = min(1.0, max(-1.0, cosine_value))
    return float(math.acos(cosine_value))


def axis_angle_rotation(axis, angle):
    """生成绕单位轴旋转 angle 的 3×3 旋转矩阵。"""
    axis = as_vector(axis, "axis", 3)
    norm = float(np.linalg.norm(axis))
    if norm <= 1.0e-15:
        raise ValueError("axis norm must be positive.")

    axis = axis / norm
    x_value = float(axis[0])
    y_value = float(axis[1])
    z_value = float(axis[2])
    angle = float(angle)

    cosine = math.cos(angle)
    sine = math.sin(angle)
    one_minus = 1.0 - cosine

    return np.asarray(
        [
            [
                cosine + x_value * x_value * one_minus,
                x_value * y_value * one_minus - z_value * sine,
                x_value * z_value * one_minus + y_value * sine,
            ],
            [
                y_value * x_value * one_minus + z_value * sine,
                cosine + y_value * y_value * one_minus,
                y_value * z_value * one_minus - x_value * sine,
            ],
            [
                z_value * x_value * one_minus - y_value * sine,
                z_value * y_value * one_minus + x_value * sine,
                cosine + z_value * z_value * one_minus,
            ],
        ],
        dtype=float,
    )


def local_rotation_transform(axis, angle):
    """构造纯旋转 4×4 变换，用于目标位姿右乘局部轴旋转。"""
    transform = np.eye(4, dtype=float)
    transform[0:3, 0:3] = axis_angle_rotation(axis, angle)
    return transform


def matlab_pose_weights_to_pinocchio(weights):
    """
    将 MATLAB inverseKinematics 权重顺序转换为 Pinocchio Motion 顺序。

    MATLAB Robotics System Toolbox 的该项目约定：
        [rotation_x, rotation_y, rotation_z,
         position_x, position_y, position_z]

    Pinocchio Motion.vector：
        [linear_x, linear_y, linear_z,
         angular_x, angular_y, angular_z]

    因此需要交换前后两个三维分块。
    """
    matlab_weights = as_vector(weights, "weights", 6)
    return np.concatenate(
        [matlab_weights[3:6], matlab_weights[0:3]]
    )


def wrapped_joint_difference(q_a, q_b):
    """计算每个旋转关节的 [-pi,pi] 包裹差值。"""
    difference = (
        np.asarray(q_a, dtype=float).reshape(-1)
        - np.asarray(q_b, dtype=float).reshape(-1)
    )
    return np.arctan2(
        np.sin(difference),
        np.cos(difference),
    )
