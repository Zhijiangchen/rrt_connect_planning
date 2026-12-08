# -*- coding: utf-8 -*-
"""
RRT 加权关节空间距离和折线路径长度。

对应 MATLAB：
    RRT_Distance.m
    RRT_PathLength.m

统一约定：
    单个关节配置：shape=(nq,)
    一条关节路径：shape=(N,nq)

距离定义：

    d(q1,q2) = sqrt(sum_i w_i * (q2_i-q1_i)^2)

其中 weight 必须是有限严格正数。配置文件使用：

    weight_i = 1 / (qPlanMax_i-qPlanMin_i)^2

因此该距离会按每个关节的安全规划范围归一化。
"""

from __future__ import absolute_import, division, print_function

import numpy as np


def _as_finite_vector(value, name):
    vector = np.asarray(
        value,
        dtype=float,
    ).reshape(-1)

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "{} must contain only finite values.".format(name)
        )

    return vector


def weighted_distance(q1, q2, weight):
    """
    对应 RRT_Distance。

    返回：
        Python float
    """
    q1 = _as_finite_vector(q1, "q1")
    q2 = _as_finite_vector(q2, "q2")
    weight = _as_finite_vector(weight, "weight")

    if (
        q1.size != q2.size
        or weight.size != q1.size
    ):
        raise ValueError(
            "q1, q2 and weight must have identical dimensions."
        )

    if np.any(weight <= 0.0):
        raise ValueError(
            "weight must contain strictly positive values."
        )

    difference = q2 - q1
    return float(
        np.sqrt(
            np.sum(
                weight
                * difference
                * difference
            )
        )
    )


def path_length(path, weight):
    """
    对应 RRT_PathLength。

    空路径和单节点路径长度均为 0。
    """
    path = np.asarray(path, dtype=float)
    weight = _as_finite_vector(weight, "weight")

    if path.size == 0:
        return 0.0

    if path.ndim == 1:
        path = path.reshape(1, -1)

    if path.ndim != 2:
        raise ValueError(
            "path must be a two-dimensional N x nq array."
        )

    if (
        path.shape[1] != weight.size
        or not np.all(np.isfinite(path))
    ):
        raise ValueError(
            "path or weight has an invalid dimension/value."
        )

    if np.any(weight <= 0.0):
        raise ValueError(
            "weight must contain strictly positive values."
        )

    if path.shape[0] < 2:
        return 0.0

    difference = np.diff(path, axis=0)
    segment_lengths = np.sqrt(
        np.sum(
            difference
            * difference
            * weight.reshape(1, -1),
            axis=1,
        )
    )

    return float(np.sum(segment_lengths))


# MATLAB 名称兼容别名。
RRT_Distance = weighted_distance
RRT_PathLength = path_length
