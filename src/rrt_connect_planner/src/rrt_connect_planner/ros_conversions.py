#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure NumPy helpers used by the ROS planning node and clients.

This module intentionally does not import rospy or generated messages, so its
coordinate and trajectory contracts can be unit-tested outside a ROS runtime.
"""
from __future__ import absolute_import, division, print_function

import math

import numpy as np


def _vector(value, name, length):
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.size != int(length) or not np.all(np.isfinite(vector)):
        raise ValueError(
            "{} must contain {} finite values.".format(name, length)
        )
    return vector


def normalize_quaternion_xyzw(quaternion):
    q = _vector(quaternion, "quaternion_xyzw", 4)
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-15:
        raise ValueError("Quaternion norm is zero.")
    q = q / norm
    # q and -q represent the same orientation. Keep a deterministic sign.
    if q[3] < 0.0:
        q = -q
    return q


def quaternion_xyzw_to_rotation(quaternion):
    x, y, z, w = normalize_quaternion_xyzw(quaternion)
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=float,
    )


def rotation_to_quaternion_xyzw(rotation):
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("rotation must be a finite 3x3 matrix.")

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(
            1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]
        ) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(
            1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]
        ) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(
            1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]
        ) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale

    return normalize_quaternion_xyzw([x, y, z, w])


def rpy_to_quaternion_xyzw(rpy):
    roll, pitch, yaw = _vector(rpy, "rpy", 3)
    half_roll = 0.5 * roll
    half_pitch = 0.5 * pitch
    half_yaw = 0.5 * yaw
    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    return normalize_quaternion_xyzw(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ]
    )


def pose_components_to_matrix(xyz, quaternion_xyzw):
    transform = np.eye(4, dtype=float)
    transform[0:3, 0:3] = quaternion_xyzw_to_rotation(quaternion_xyzw)
    transform[0:3, 3] = _vector(xyz, "xyz", 3)
    return transform


def matrix_to_pose_components(transform):
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("transform must be a finite 4x4 matrix.")
    if not np.allclose(transform[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError("transform last row must be [0,0,0,1].")
    return (
        transform[0:3, 3].copy(),
        rotation_to_quaternion_xyzw(transform[0:3, 0:3]),
    )


def reorder_joint_positions(names, positions, desired_names):
    desired_names = [str(name) for name in desired_names]
    positions = np.asarray(positions, dtype=float).reshape(-1)
    if not np.all(np.isfinite(positions)):
        raise ValueError("Joint positions contain NaN or Inf.")

    names = [str(name) for name in names]
    if not names:
        if positions.size != len(desired_names):
            raise ValueError(
                "Unnamed start state has {} positions, expected {}.".format(
                    positions.size, len(desired_names)
                )
            )
        return positions.copy()

    if len(names) != positions.size:
        raise ValueError("JointState name/position lengths differ.")
    if len(set(names)) != len(names):
        raise ValueError("JointState contains duplicate joint names.")

    index = dict((name, idx) for idx, name in enumerate(names))
    missing = [name for name in desired_names if name not in index]
    if missing:
        raise ValueError(
            "JointState is missing configured joints: {}.".format(
                ", ".join(missing)
            )
        )
    return np.asarray(
        [positions[index[name]] for name in desired_names], dtype=float
    )


def validate_trajectory_arrays(time_values, q, dq, ddq, nq=None):
    time_values = np.asarray(time_values, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    ddq = np.asarray(ddq, dtype=float)

    if q.ndim != 2 or dq.ndim != 2 or ddq.ndim != 2:
        raise ValueError("q, dq and ddq must be 2-D matrices.")
    if q.shape != dq.shape or q.shape != ddq.shape:
        raise ValueError("q, dq and ddq shapes must be identical.")
    if time_values.size != q.shape[0]:
        raise ValueError("time length must equal trajectory row count.")
    if nq is not None and q.shape[1] != int(nq):
        raise ValueError("trajectory joint dimension does not match nq.")
    if time_values.size < 2:
        raise ValueError("trajectory must contain at least two samples.")
    if not (
        np.all(np.isfinite(time_values))
        and np.all(np.isfinite(q))
        and np.all(np.isfinite(dq))
        and np.all(np.isfinite(ddq))
    ):
        raise ValueError("trajectory arrays contain NaN or Inf.")
    if abs(float(time_values[0])) > 1.0e-9:
        raise ValueError("trajectory time must start at zero.")
    if np.any(np.diff(time_values) <= 0.0):
        raise ValueError("trajectory time must be strictly increasing.")

    return time_values, q, dq, ddq
