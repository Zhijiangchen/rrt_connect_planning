#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
世界 TCP 目标工作空间 + 精确 IK 可行性显示测试。

对应用户提供的 MATLAB 测试脚本：
    - 建立 E03 安装位姿与障碍环境；
    - 执行 check_goal_workspace 几何预检查；
    - 几何通过后执行带限位和全臂碰撞约束的精确 IK；
    - 可选执行采摘区域先验；
    - 显示目标 TCP、对应法兰/P 点、姿态坐标轴和失败采样点；
    - 验证 world/base/TCP 坐标变换合同。

Step 13 已提供真实 check_goal_workspace.py；本测试现在可以继续进入
几何预检查、精确 IK 和三维分类阶段。
"""
from __future__ import absolute_import, division, print_function

import os
import sys

import numpy as np
import rospy

from rrt_connect_planner import (
    MissingPlannerDependency,
    assess_harvest_workspace_prior,
    e03_config,
    e03_fk,
    e03_ik,
    obstacle_create,
    pose_matrix_from_xyz_rpy,
)
from rrt_connect_planner.visualization import show_rrt_test_scene
from rrt_connect_planner.visualization.common import configure_matplotlib_backend, safe_3d_legend
from rrt_connect_planner.workspace_checks import check_goal_workspace


def _vector_param(name, default, length=3):
    value = np.asarray(rospy.get_param(name, default), dtype=float).reshape(-1)
    if value.size != int(length) or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain {} finite values.".format(name, length))
    return value


def _optional_path_param(name):
    value = str(rospy.get_param(name, "")).strip()
    return value if value else None


def _expand_axis_to_point(ax, point, margin):
    point = np.asarray(point, dtype=float).reshape(3)
    margin = float(margin)
    xlim = ax.get_xlim3d()
    ylim = ax.get_ylim3d()
    zlim = ax.get_zlim3d()
    ax.set_xlim3d(min(xlim[0], point[0] - margin), max(xlim[1], point[0] + margin))
    ax.set_ylim3d(min(ylim[0], point[1] - margin), max(ylim[1], point[1] + margin))
    ax.set_zlim3d(min(zlim[0], point[2] - margin), max(zlim[1], point[2] + margin))


def _print_workspace_report(target_xyz, target_rpy, workspace_report, ik_report):
    print("\n========== Goal workspace pre-check ==========")
    print("TCP world XYZ: {} m".format(np.array2string(target_xyz, precision=6)))
    print("TCP world RPY: {} deg".format(np.array2string(np.rad2deg(target_rpy), precision=6)))
    print("Accepted: {}".format(int(bool(workspace_report.accepted))))
    print("Reason: {}".format(workspace_report.reason))
    print(
        "Workspace centre: {} m".format(
            np.array2string(np.asarray(workspace_report.workspaceCenterWorld), precision=6)
        )
    )
    print(
        "Flange spherical radius: {:.6f} / {:.6f} m".format(
            float(workspace_report.sphericalRadius),
            float(workspace_report.outerRadius),
        )
    )
    print(
        "Flange cylindrical radius: {:.6f} / {:.6f} m".format(
            float(workspace_report.cylindricalRadius),
            float(workspace_report.innerCylinderRadius),
        )
    )
    obstacle_name = str(getattr(workspace_report, "toolObstacleName", ""))
    if obstacle_name:
        print("Obstacle: {}".format(obstacle_name))
    if ik_report is not None:
        print("Exact collision-free IK: {}".format(int(bool(ik_report.success))))
        print("IK reason: {}".format(ik_report.reason))
        print("Pose-valid IK count: {}".format(int(getattr(ik_report, "poseValidCount", 0))))
        print("Limit-valid IK count: {}".format(int(getattr(ik_report, "limitValidCount", 0))))
        print("Collision-free IK count: {}".format(int(getattr(ik_report, "collisionFreeCount", 0))))
    print("==============================================")


def _print_harvest_prior(report):
    if report is None:
        return
    print("\n========== Harvest-region placement prior ==========")
    print("Samples: {}".format(int(report.numberOfSamples)))
    print("Geometric coverage: {:.1f} %".format(100.0 * float(report.geometryCoverage)))
    print("Bounded-IK coverage: {:.1f} %".format(100.0 * float(report.boundedIKCoverage)))
    print("Entire sampled region reachable: {}".format(int(bool(report.allRegionPriorReachable))))
    print("Points blocked by environment: {}".format(int(report.environmentBlockedCount)))
    if not bool(report.allRegionPriorReachable):
        if bool(report.baseAdjustmentApplicable):
            print(
                "Unverified geometric base candidate: {} m".format(
                    np.array2string(np.asarray(report.suggestedBaseXYZWorld), precision=5)
                )
            )
        else:
            print(
                "Base adjustment is not sufficient: the harvest region itself "
                "intersects environment clearance."
            )
        print("Magenta crosses mark points that failed geometry or bounded IK.")
    print("====================================================")


def main():
    rospy.init_node("test_goal_workspace_feasibility", anonymous=False)

    mounting_mode = str(rospy.get_param("~mounting_mode", "pedestal"))
    base_xyz = _vector_param("~base_xyz_world", [0.0, 0.0, 0.0])
    base_rpy_deg = _vector_param("~base_rpy_deg", [0.0, 0.0, 0.0])
    target_xyz = _vector_param("~target_xyz_world", [0.5, 0.0, 0.35])
    target_rpy_deg = _vector_param("~target_rpy_deg", [0.0, 90.0, 0.0])
    run_harvest_prior = bool(rospy.get_param("~run_harvest_prior", True))
    show_window = bool(rospy.get_param("~show_window", True))
    block_window = bool(rospy.get_param("~block_window", True))
    figure_file = str(rospy.get_param("~figure_file", "")).strip()

    backend_report = configure_matplotlib_backend(show_window=show_window)
    if show_window and not bool(backend_report.get("interactive_available", False)):
        rospy.logwarn(
            "Requested an interactive Matplotlib window, but Docker/X11 is not available: %s. "
            "Falling back to the Agg backend and saving a PNG instead.",
            backend_report.get("reason", "unknown"),
        )
        show_window = False
        block_window = False
        if not figure_file:
            figure_file = os.path.expanduser(
                "~/rrt_connect_outputs/goal_workspace_feasibility.png"
            )
    rospy.loginfo(
        "Matplotlib backend selected: %s; interactive_available=%s",
        backend_report.get("backend", "unknown"),
        bool(backend_report.get("interactive_available", False)),
    )

    cfg = e03_config(
        mounting_mode=mounting_mode,
        base_xyz_world=base_xyz,
        base_rpy_world=np.deg2rad(base_rpy_deg),
        yaml_path=_optional_path_param("~config_file"),
        urdf_path=_optional_path_param("~urdf_file"),
        load_robot_model=True,
    )
    obstacle = obstacle_create(cfg)
    q_init = np.asarray(cfg.qPlanningStart, dtype=float).reshape(-1)
    target_rpy = np.deg2rad(target_rpy_deg)
    target_transform = pose_matrix_from_xyz_rpy(target_xyz, target_rpy)

    workspace_report = check_goal_workspace(cfg, obstacle, target_transform)

    harvest_prior_report = None
    prior_cfg = getattr(getattr(cfg.environment, "harvestRegion", None), "priorCheck", None)
    if (
        run_harvest_prior
        and bool(getattr(cfg.environment.harvestRegion, "enabled", False))
        and bool(getattr(prior_cfg, "enabled", False))
    ):
        harvest_prior_report = assess_harvest_workspace_prior(cfg, obstacle)

    ik_report = None
    if bool(workspace_report.accepted):
        ik_options = cfg.ik.copy()
        ik_options.initialGuess = q_init.copy()
        ik_options.obstacle = obstacle
        ik_options.maxSolveTime = float(cfg.planning.ikTime)
        _, ik_report = e03_ik(cfg, target_transform, ik_options)

    figure = show_rrt_test_scene(cfg, obstacle, q_init, show=False)
    ax = figure._rrt_axes
    default_view_angle = np.asarray(cfg.visualization.viewAngle, dtype=float).reshape(-1)
    if default_view_angle.size != 2:
        default_view_angle = np.asarray([-45.0, 25.0], dtype=float)
    view_azimuth = float(rospy.get_param("~view_azimuth", float(default_view_angle[0])))
    view_elevation = float(rospy.get_param("~view_elevation", float(default_view_angle[1])))
    ax.view_init(elev=view_elevation, azim=view_azimuth)
    try:
        figure.canvas.manager.set_window_title("E03 workspace and target-pose feasibility")
    except Exception:
        pass

    if harvest_prior_report is not None:
        failed_geometry = np.asarray(harvest_prior_report.failedGeometryPoints, dtype=float).reshape(-1, 3)
        failed_ik = np.asarray(harvest_prior_report.failedIKPoints, dtype=float).reshape(-1, 3)
        failed_points = np.vstack((failed_geometry, failed_ik))
        if failed_points.size:
            failed_points = np.unique(np.round(failed_points, decimals=12), axis=0)
            ax.scatter(
                failed_points[:, 0], failed_points[:, 1], failed_points[:, 2],
                s=55, c=[(0.90, 0.05, 0.70)], marker="x", linewidths=1.6,
            )

    if bool(workspace_report.accepted) and ik_report is not None and bool(ik_report.success):
        target_color = np.asarray([0.10, 0.80, 0.20])
        target_label = "GOAL: terminal IK exists (path connectivity not checked)"
    elif bool(workspace_report.accepted):
        target_color = np.asarray([1.00, 0.55, 0.05])
        target_label = "GOAL: envelope passed, collision-free IK not found in budget"
    else:
        target_color = np.asarray([0.95, 0.10, 0.10])
        target_label = "GOAL REJECTED: {}".format(workspace_report.reason)

    ax.scatter(
        [target_xyz[0]], [target_xyz[1]], [target_xyz[2]],
        s=150, c=[tuple(target_color)], edgecolors="black", linewidths=1.5,
        label=target_label,
    )

    flange_transform = np.asarray(workspace_report.TWorldFlangeGoal, dtype=float).reshape(4, 4)
    flange_xyz = flange_transform[:3, 3]
    ax.scatter(
        [flange_xyz[0]], [flange_xyz[1]], [flange_xyz[2]],
        s=75, c=[(1.00, 0.80, 0.05)], marker="D",
        edgecolors=(0.25, 0.20, 0.00),
    )
    ax.plot(
        [flange_xyz[0], target_xyz[0]],
        [flange_xyz[1], target_xyz[1]],
        [flange_xyz[2], target_xyz[2]],
        linestyle="--", color=(0.25, 0.25, 0.25), linewidth=1.2,
    )
    ax.text(flange_xyz[0], flange_xyz[1], flange_xyz[2], "  flange/P", color=(0.35, 0.28, 0.00), fontweight="bold")
    ax.text(
        target_xyz[0], target_xyz[1], target_xyz[2], "  " + target_label,
        color=tuple(0.70 * target_color), fontweight="bold", fontsize=11,
    )

    orientation_scale = 0.10
    orientation_colors = [(1.00, 0.15, 0.15), (0.10, 0.70, 0.15), (0.10, 0.30, 1.00)]
    rotation = target_transform[:3, :3]
    for axis_index in range(3):
        direction = orientation_scale * rotation[:, axis_index]
        ax.quiver(
            target_xyz[0], target_xyz[1], target_xyz[2],
            direction[0], direction[1], direction[2],
            color=orientation_colors[axis_index], linewidth=2.0,
            arrow_length_ratio=0.20,
        )

    _expand_axis_to_point(ax, target_xyz, 0.12)
    safe_3d_legend(ax, loc="best")
    figure.canvas.draw_idle()

    _print_workspace_report(target_xyz, target_rpy, workspace_report, ik_report)
    _print_harvest_prior(harvest_prior_report)

    fk = e03_fk(cfg, np.asarray(cfg.qHome, dtype=float))
    composition_error = float(
        np.linalg.norm(
            np.asarray(fk.TWorldTCP) - np.dot(np.asarray(fk.TWorldBase), np.asarray(fk.TBaseTCP)),
            ord="fro",
        )
    )
    if composition_error >= 1.0e-9:
        raise AssertionError("world/base/TCP transform contract failed: {:.3e}".format(composition_error))
    print("world, base_link and TCP transforms are consistent.")

    if figure_file:
        figure_file = os.path.abspath(os.path.expanduser(figure_file))
        folder = os.path.dirname(figure_file)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        figure.savefig(figure_file, dpi=160, bbox_inches="tight")
        print("Figure saved: {}".format(figure_file))

    import matplotlib.pyplot as plt
    if show_window:
        plt.show(block=block_window)
    else:
        plt.close(figure)


if __name__ == "__main__":
    try:
        main()
    except MissingPlannerDependency as exc:
        rospy.logerr("Missing planner dependency: %s", str(exc))
        sys.exit(2)
    except Exception as exc:
        rospy.logerr("Goal workspace feasibility test failed: %s", str(exc))
        raise
