# -*- coding: utf-8 -*-
"""
时间参数化算法选择适配器。

本文件不包含算法实现。四个 MATLAB 文件分别保存在四个独立 Python 文件：
    trajectory_time_parameterization.py
    trajectory_time_parameterization_polyline_safe.py
    trajectory_time_parameterization_bspline.py
    trajectory_time_parameterization_toppra.py
"""

from __future__ import absolute_import

from .trajectory_time_parameterization import trajectory_time_parameterization
from .trajectory_time_parameterization_bspline import (
    trajectory_time_parameterization_bspline,
)
from .trajectory_time_parameterization_polyline_safe import (
    trajectory_time_parameterization_polyline_safe,
)
from .trajectory_time_parameterization_toppra import (
    trajectory_time_parameterization_toppra,
)

__all__ = [
    "trajectory_time_parameterization",
    "trajectory_time_parameterization_polyline_safe",
    "trajectory_time_parameterization_bspline",
    "trajectory_time_parameterization_toppra",
]
