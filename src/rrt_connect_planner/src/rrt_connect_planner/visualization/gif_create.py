# -*- coding: utf-8 -*-
"""对应 MATLAB `gif_create.m`。

使用 Matplotlib + PillowWriter 保存循环 GIF。机器人优先绘制 URDF visual mesh，
无法加载 mesh 时退化为关节骨架。所有环境、工作空间和 TCP 轨迹都在 world
坐标系中绘制。
"""
from __future__ import absolute_import, division, print_function

from datetime import datetime
import os

import numpy as np

from ..config_node import ConfigNode
from .common import (
    RobotArtist,
    calculate_environment_plot_limits,
    calculate_full_scene_plot_limits,
    calculate_path_plot_limits,
    calculate_tcp_positions,
    calculate_workspace_plot_limits,
    densify_joint_path,
    draw_environment,
    format_joint_angle_text,
    require_matplotlib,
    safe_3d_legend,
    set_axes_equal_limits,
    validate_plot_limits,
)
from .show_goal_workspace_volume import show_goal_workspace_volume
from .show_harvest_workspace import show_harvest_workspace


def _as_options(options):
    if options is None:
        options = ConfigNode()
    elif isinstance(options, dict):
        options = ConfigNode.from_mapping(options)
    elif hasattr(options, "copy"):
        options = options.copy()
    else:
        raise TypeError("options must be dict, ConfigNode or None.")

    defaults = {
        "frameRate": 20.0,
        "maxAnimationJointStep": np.deg2rad(2.0),
        # [azimuth, elevation] in degrees.  -45 views the scene from the +X side,
        # avoiding the forbidden/-X side as the default camera position.
        "viewAngle": [-45.0, 25.0],
        "plotLimits": None,
        "figurePosition": [120, 70, 1050, 800],
        "livePause": True,
        "showEnvironment": True,
        "showWorkspaceEnvelope": True,
        "showHarvestWorkspace": True,
        # MATLAB-like global scene view is the default.  Use viewMode="path"
        # only when a deliberately local close-up is desired.
        "viewMode": "global",
        "globalSceneMarginRatio": 0.10,
        "showWindow": True,
        "dpi": 100,
        "gifFile": "RRT_Connect_Animation_{}.gif".format(datetime.now().strftime("%Y%m%d_%H%M%S")),
    }
    for name, value in defaults.items():
        if not hasattr(options, name) or getattr(options, name) is None:
            setattr(options, name, value)

    options.frameRate = float(options.frameRate)
    options.maxAnimationJointStep = float(options.maxAnimationJointStep)
    options.viewAngle = np.asarray(options.viewAngle, dtype=float).reshape(-1)
    if not np.isfinite(options.frameRate) or options.frameRate <= 0.0:
        raise ValueError("options.frameRate must be finite and positive.")
    if not np.isfinite(options.maxAnimationJointStep) or options.maxAnimationJointStep <= 0.0:
        raise ValueError("options.maxAnimationJointStep must be finite and positive.")
    if options.viewAngle.size != 2 or not np.all(np.isfinite(options.viewAngle)):
        raise ValueError("options.viewAngle must be [azimuth,elevation].")
    for name in ("livePause", "showEnvironment", "showWorkspaceEnvelope", "showHarvestWorkspace", "showWindow"):
        if not isinstance(getattr(options, name), (bool, np.bool_)):
            raise ValueError("options.{} must be bool.".format(name))
    options.viewMode = str(getattr(options, "viewMode", "global")).strip().lower()
    if options.viewMode in ("global_scene", "scene", "full", "full_scene", "matlab"):
        options.viewMode = "global"
    if options.viewMode not in ("global", "workspace", "environment", "path"):
        raise ValueError("options.viewMode must be global, workspace, environment or path.")
    options.globalSceneMarginRatio = float(getattr(options, "globalSceneMarginRatio", 0.10))
    if not np.isfinite(options.globalSceneMarginRatio) or options.globalSceneMarginRatio < 0.0:
        raise ValueError("options.globalSceneMarginRatio must be finite and non-negative.")
    options.gifFile = os.path.abspath(os.path.expanduser(str(options.gifFile)))
    if options.plotLimits is not None:
        options.plotLimits = validate_plot_limits(options.plotLimits)
    return options


def gif_create(cfg, obstacle, p_raw, p_short, options=None):
    options = _as_options(options)
    p_short = np.asarray(p_short, dtype=float)
    if p_short.ndim != 2 or p_short.shape[0] < 1:
        raise ValueError("PShort is empty or not a two-dimensional path.")
    if p_short.shape[1] != int(cfg.nq):
        raise ValueError("PShort must have {} columns.".format(cfg.nq))
    if p_raw is None or np.asarray(p_raw).size == 0:
        p_raw = p_short
    p_raw = np.asarray(p_raw, dtype=float)
    if p_raw.ndim != 2 or p_raw.shape[1] != int(cfg.nq):
        raise ValueError("PRaw must have shape N x cfg.nq.")

    animation_path = densify_joint_path(p_short, options.maxAnimationJointStep)
    raw_tcp = calculate_tcp_positions(cfg, p_raw)
    short_tcp = calculate_tcp_positions(cfg, p_short)
    animation_tcp = calculate_tcp_positions(cfg, animation_path)
    all_tcp = np.vstack((raw_tcp, short_tcp, animation_tcp))

    if options.plotLimits is not None:
        plot_limits = options.plotLimits
    elif options.viewMode == "global":
        plot_limits = calculate_full_scene_plot_limits(
            cfg,
            obstacle,
            tcp_positions=all_tcp,
            joint_path=np.vstack((p_raw, p_short, animation_path)),
            include_workspace=bool(options.showWorkspaceEnvelope),
            include_environment=bool(options.showEnvironment),
            include_harvest_workspace=bool(options.showHarvestWorkspace),
            margin_ratio=float(options.globalSceneMarginRatio),
        )
    elif options.viewMode == "workspace":
        plot_limits = calculate_workspace_plot_limits(cfg, all_tcp)
    elif options.viewMode == "environment":
        plot_limits = calculate_environment_plot_limits(obstacle, all_tcp)
    else:
        plot_limits = calculate_path_plot_limits(all_tcp)
    plot_limits = validate_plot_limits(plot_limits)

    output_folder = os.path.dirname(options.gifFile)
    if output_folder and not os.path.isdir(output_folder):
        os.makedirs(output_folder)
    if os.path.isfile(options.gifFile):
        os.remove(options.gifFile)

    plt, _ = require_matplotlib()
    try:
        from matplotlib.animation import PillowWriter
    except ImportError as exc:
        raise ImportError("GIF creation requires matplotlib PillowWriter/Pillow: {}".format(exc))

    figure = plt.figure(figsize=(10.5, 8.0), facecolor="white")
    ax = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.06, right=0.83, bottom=0.13, top=0.94)
    robot_artist = RobotArtist(ax, cfg, animation_path[0], show_frames=False, prefer_meshes=True)

    if options.showEnvironment:
        draw_environment(ax, obstacle, show_names=True)
    if options.showWorkspaceEnvelope:
        show_goal_workspace_volume(ax, cfg, obstacle)
    if options.showHarvestWorkspace:
        show_harvest_workspace(ax, cfg)

    ax.plot(raw_tcp[:, 0], raw_tcp[:, 1], raw_tcp[:, 2], "--", color=(0.20, 0.20, 0.20), linewidth=1.5, label="RRT raw TCP path")
    ax.plot(short_tcp[:, 0], short_tcp[:, 1], short_tcp[:, 2], "-", color=(0.10, 0.80, 0.20), linewidth=2.5, label="final TCP path")
    ax.scatter([short_tcp[0, 0]], [short_tcp[0, 1]], [short_tcp[0, 2]], s=70, color=(0.10, 0.80, 0.20), edgecolors="black", label="start TCP")
    ax.scatter([short_tcp[-1, 0]], [short_tcp[-1, 1]], [short_tcp[-1, 2]], s=70, color=(0.95, 0.10, 0.10), edgecolors="black", label="goal TCP")
    current_marker = ax.scatter([animation_tcp[0, 0]], [animation_tcp[0, 1]], [animation_tcp[0, 2]], s=85, color=(0.10, 0.40, 1.00), edgecolors="black", label="current TCP")
    executed_line, = ax.plot([], [], [], color=(0.10, 0.40, 1.00), linewidth=2.0, label="executed TCP path")

    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.grid(True)
    set_axes_equal_limits(ax, plot_limits)
    ax.view_init(elev=float(options.viewAngle[1]), azim=float(options.viewAngle[0]))
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    safe_3d_legend(ax, loc="best")
    joint_text = figure.text(
        0.5, 0.035, format_joint_angle_text(animation_path[0]),
        ha="center", va="center", fontsize=10, fontweight="bold", family="monospace",
        bbox=dict(facecolor=(0.95, 0.95, 0.95), edgecolor=(0.70, 0.70, 0.70), boxstyle="round,pad=0.35"),
    )

    writer = PillowWriter(fps=options.frameRate, metadata={"loop": 0})
    executed = []
    print("Creating GIF with {} frames: {}".format(animation_path.shape[0], options.gifFile))
    with writer.saving(figure, options.gifFile, dpi=float(options.dpi)):
        for index in range(animation_path.shape[0]):
            robot_artist.update(animation_path[index])
            executed.append(animation_tcp[index].copy())
            executed_array = np.asarray(executed)
            executed_line.set_data(executed_array[:, 0], executed_array[:, 1])
            executed_line.set_3d_properties(executed_array[:, 2])
            current_marker._offsets3d = (
                [animation_tcp[index, 0]],
                [animation_tcp[index, 1]],
                [animation_tcp[index, 2]],
            )
            joint_text.set_text(format_joint_angle_text(animation_path[index]))
            ax.set_title("E03 global-scene RRT playback  {} / {}".format(index + 1, animation_path.shape[0]))
            figure.canvas.draw()
            writer.grab_frame()
            if options.livePause and options.showWindow:
                plt.pause(1.0 / options.frameRate)

    ax.set_title("E03 reached the goal: GIF saved")
    figure.canvas.draw_idle()
    print("GIF saved: {}".format(options.gifFile))
    if options.showWindow:
        plt.show(block=False)
    return options.gifFile, figure
