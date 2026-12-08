# -*- coding: utf-8 -*-
"""对应 MATLAB `show_harvest_workspace.m`。"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .common import draw_box, pose_matrix_from_xyz_rpy


def show_harvest_workspace(ax, cfg):
    if not hasattr(cfg, "environment") or not hasattr(cfg.environment, "harvestRegion"):
        return None
    region = cfg.environment.harvestRegion
    if not bool(getattr(region, "enabled", False)):
        return None

    size_vector = np.asarray(region.size, dtype=float).reshape(-1)
    xyz = np.asarray(region.xyz, dtype=float).reshape(-1)
    rpy = np.asarray(region.rpy, dtype=float).reshape(-1)
    if size_vector.size != 3 or np.any(size_vector <= 0.0) or not np.all(np.isfinite(size_vector)):
        raise ValueError("harvestRegion.size must contain three finite positive values.")
    if xyz.size != 3 or rpy.size != 3 or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(rpy)):
        raise ValueError("harvestRegion xyz/rpy must contain three finite values.")

    color = tuple(np.asarray(getattr(region, "color", [0.15, 0.85, 0.45]), dtype=float).reshape(3))
    face_alpha = float(getattr(region, "faceAlpha", 0.16))
    edge_alpha = float(getattr(region, "edgeAlpha", 0.65))
    name = str(getattr(region, "name", "harvest_workspace"))
    transform = pose_matrix_from_xyz_rpy(xyz, rpy)
    handle = draw_box(
        ax, size_vector, transform,
        face_color=color,
        face_alpha=face_alpha,
        edge_color=tuple(0.65 * np.asarray(color)),
        edge_alpha=edge_alpha,
        line_width=1.8,
        label=name,
    )
    ax.text(
        xyz[0], xyz[1], xyz[2], "  " + name,
        color=tuple(0.55 * np.asarray(color)), fontweight="bold",
    )
    return handle
