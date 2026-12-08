# -*- coding: utf-8 -*-
"""
RRT 均匀采样和目标偏置。

对应 MATLAB：
    RRT_sample.m

注意：
    MATLAB 和 NumPy/Python 的随机数生成器不同，因此相同 randomSeed
    不能保证逐样本完全相同。回归测试应比较边界、分布、成功率和最终
    证书，而不是要求两种语言生成完全相同的随机树。
"""

from __future__ import absolute_import, division, print_function

import random

import numpy as np


def _random_scalar(random_generator):
    if random_generator is None:
        return float(np.random.random())

    if hasattr(random_generator, "random_sample"):
        return float(random_generator.random_sample())

    if hasattr(random_generator, "random"):
        return float(random_generator.random())

    if hasattr(random_generator, "rand"):
        return float(random_generator.rand())

    raise TypeError(
        "Unsupported random-generator interface."
    )


def _uniform_vector(
    random_generator,
    lower,
    upper,
):
    if random_generator is None:
        return lower + np.random.random(
            lower.size
        ) * (upper - lower)

    if hasattr(random_generator, "uniform"):
        try:
            value = random_generator.uniform(
                lower,
                upper,
                size=lower.size,
            )
            return np.asarray(
                value,
                dtype=float,
            ).reshape(-1)
        except TypeError:
            return np.asarray(
                [
                    random_generator.uniform(
                        float(low),
                        float(high),
                    )
                    for low, high in zip(lower, upper)
                ],
                dtype=float,
            )

    return lower + np.asarray(
        [
            _random_scalar(random_generator)
            for _ in range(lower.size)
        ],
        dtype=float,
    ) * (upper - lower)


def rrt_sample(
    iteration,
    q_min,
    q_max,
    q_bias,
    goal_bias,
    random_generator=None,
):
    """
    均匀采样，并以 goal_bias 概率直接返回对侧树根/偏置构型。

    iteration 当前只用于输入检查，与 MATLAB 原函数一致。
    """
    if (
        not isinstance(iteration, (int, np.integer))
        or int(iteration) < 1
    ):
        raise ValueError(
            "iteration must be a positive integer."
        )

    q_min = np.asarray(
        q_min,
        dtype=float,
    ).reshape(-1)
    q_max = np.asarray(
        q_max,
        dtype=float,
    ).reshape(-1)
    q_bias = np.asarray(
        q_bias,
        dtype=float,
    ).reshape(-1)

    if (
        q_min.size != q_max.size
        or q_bias.size != q_min.size
        or q_min.size == 0
        or not np.all(np.isfinite(q_min))
        or not np.all(np.isfinite(q_max))
        or not np.all(np.isfinite(q_bias))
        or np.any(q_min >= q_max)
    ):
        raise ValueError(
            "q_min, q_max or q_bias is invalid."
        )

    if (
        not np.isscalar(goal_bias)
        or not np.isfinite(float(goal_bias))
        or float(goal_bias) < 0.0
        or float(goal_bias) > 1.0
    ):
        raise ValueError(
            "goal_bias must lie in [0,1]."
        )

    if (
        np.any(q_bias < q_min)
        or np.any(q_bias > q_max)
    ):
        raise ValueError(
            "q_bias lies outside the planning limits."
        )

    if _random_scalar(random_generator) < float(goal_bias):
        return q_bias.copy()

    return _uniform_vector(
        random_generator,
        q_min,
        q_max,
    )


def make_random_state(random_seed):
    """
    创建 Melodic/Python2 与 Noetic/Python3 均可用的局部 NumPy RNG。
    """
    return np.random.RandomState(
        int(random_seed)
    )


# MATLAB 名称兼容别名。
RRT_sample = rrt_sample
