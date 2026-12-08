# -*- coding: utf-8 -*-
"""
RRT 加权关节空间 Steer。

对应 MATLAB：
    RRT_Steer.m
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .metric import weighted_distance


def rrt_steer(
    q_nearest,
    q_target,
    step_size,
    weight,
):
    """
    从 q_nearest 朝 q_target 移动，但加权距离不超过 step_size。

    q_new = q_nearest
            + min(1, step_size/distance)
              * (q_target-q_nearest)
    """
    q_nearest = np.asarray(
        q_nearest,
        dtype=float,
    ).reshape(-1)
    q_target = np.asarray(
        q_target,
        dtype=float,
    ).reshape(-1)
    weight = np.asarray(
        weight,
        dtype=float,
    ).reshape(-1)

    if (
        not np.isscalar(step_size)
        or not np.isfinite(float(step_size))
        or float(step_size) <= 0.0
    ):
        raise ValueError(
            "step_size must be a finite positive scalar."
        )

    distance = weighted_distance(
        q_nearest,
        q_target,
        weight,
    )

    if distance <= 1.0e-14:
        return q_nearest.copy()

    scale = min(
        1.0,
        float(step_size) / distance,
    )

    return (
        q_nearest
        + scale * (q_target - q_nearest)
    )


# MATLAB 名称兼容别名。
RRT_Steer = rrt_steer
