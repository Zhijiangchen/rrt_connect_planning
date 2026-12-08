# -*- coding: utf-8 -*-
"""对应 MATLAB `show_RRT_test_scene.m`。"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .common import (
    RobotArtist,
    draw_environment,
    format_joint_angle_text,
    require_matplotlib,
    set_axes_equal_limits,
)
from .show_goal_workspace_volume import show_goal_workspace_volume
from .show_harvest_workspace import show_harvest_workspace


def show_rrt_test_scene(cfg=None, obstacle=None, q=None, show=True):
    if cfg is None:
        from ..e03_config import e03_config
        cfg = e03_config(load_robot_model=True)
    if obstacle is None:
        from ..obstacle_environment import obstacle_create
        obstacle = obstacle_create(cfg)
    if q is None:
        q = cfg.qHome
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != int(cfg.nq):
        raise ValueError("q must contain {} joint angles; got {}.".format(cfg.nq, q.size))

    plt, _ = require_matplotlib()
    figure = plt.figure(figsize=(10.0, 8.0), facecolor="white")
    try:
        figure.canvas.manager.set_window_title("E03/AUBO-compatible rotatable RRT scene")
    except Exception:
        pass
    ax = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.06, right=0.86, bottom=0.13, top=0.94)

    robot_artist = RobotArtist(ax, cfg, q, show_frames=True, prefer_meshes=True)
    draw_environment(ax, obstacle, show_names=True)
    show_goal_workspace_volume(ax, cfg, obstacle)
    show_harvest_workspace(ax, cfg)

    tcp = cfg.robot.world_frame_placement(q, str(cfg.eeName))
    tcp_position = np.asarray(tcp.translation, dtype=float).reshape(3)
    ax.scatter(
        [tcp_position[0]], [tcp_position[1]], [tcp_position[2]],
        s=80, facecolors="none", edgecolors="red", linewidths=2.0,
        label="TCP",
    )

    center = cfg.robot.world_frame_placement(
        np.asarray(cfg.qHome, dtype=float),
        str(cfg.manufacturer.workspaceCenterBody),
    )
    center_position = np.asarray(center.translation, dtype=float).reshape(3)
    flange = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.flangeName))
    home_tcp = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.eeName))
    tcp_offset = np.linalg.norm(
        np.asarray(home_tcp.translation, dtype=float).reshape(3)
        - np.asarray(flange.translation, dtype=float).reshape(3)
    )
    radius = float(cfg.manufacturer.maximumReach) + tcp_offset + 0.08
    limits = np.column_stack((center_position - radius, center_position + radius))
    set_axes_equal_limits(ax, limits)

    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.grid(True)
    ax.view_init(elev=25.0, azim=-45.0)
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_title(
        "E03 + RRT test scene | TCP: ({:.3f}, {:.3f}, {:.3f}) m".format(
            tcp_position[0], tcp_position[1], tcp_position[2]
        )
    )
    figure.text(
        0.5, 0.035, format_joint_angle_text(q),
        ha="center", va="center", fontsize=10, fontweight="bold",
        family="monospace",
        bbox=dict(facecolor=(0.95, 0.95, 0.95), edgecolor=(0.70, 0.70, 0.70), boxstyle="round,pad=0.35"),
    )
    figure._rrt_robot_artist = robot_artist
    figure._rrt_axes = ax
    figure.canvas.draw_idle()
    if show:
        plt.show(block=False)
    return figure


show_RRT_test_scene = show_rrt_test_scene
