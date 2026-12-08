#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS 测试节点：验证 RRT 公共数学、边检查和完整路径检查接口。

本节点使用真实 E03 URDF 和 Pinocchio 碰撞环境。默认只打印状态，不强制
要求测试小边有效；确认现场配置后可设置 require_valid=true。
"""

from __future__ import absolute_import, division, print_function

import numpy as np
import rospy

from rrt_connect_planner import (
    e03_config,
    obstacle_create,
    path_length,
    rrt_nearest,
    rrt_obstacle_free,
    rrt_steer,
    rrt_validate_path,
    weighted_distance,
)
from rrt_connect_planner.tree import Tree


def main():
    rospy.init_node(
        "test_rrt_path_functions"
    )

    mounting_mode = rospy.get_param(
        "~mounting_mode",
        "pedestal",
    )
    config_file = rospy.get_param(
        "~config_file",
        None,
    )
    require_valid = bool(
        rospy.get_param(
            "~require_valid",
            False,
        )
    )

    cfg = e03_config(
        mounting_mode=mounting_mode,
        yaml_path=config_file,
        load_robot_model=True,
    )
    obstacle = obstacle_create(cfg)

    q_start = np.asarray(
        cfg.qPlanningStart,
        dtype=float,
    ).reshape(-1)

    q_target = q_start.copy()
    q_target[1] = np.clip(
        q_target[1] + np.deg2rad(1.0),
        obstacle.qMin[1],
        obstacle.qMax[1],
    )

    distance = weighted_distance(
        q_start,
        q_target,
        obstacle.Weight,
    )
    q_steered = rrt_steer(
        q_start,
        q_target,
        obstacle.stepSize,
        obstacle.Weight,
    )

    tree = Tree(q_start)
    tree.add(q_steered, 0)
    nearest_index, nearest_distance = (
        rrt_nearest(
            tree,
            q_target,
            obstacle.Weight,
        )
    )

    edge_valid, edge_detail = (
        rrt_obstacle_free(
            q_start,
            q_target,
            obstacle,
            False,
            5.0,
        )
    )

    path = np.vstack(
        [q_start, q_target]
    )
    path_valid, path_report = (
        rrt_validate_path(
            path,
            obstacle,
            5.0,
        )
    )

    rospy.loginfo(
        "weighted distance: %.12f",
        distance,
    )
    rospy.loginfo(
        "steered q: %s",
        str(q_steered.tolist()),
    )
    rospy.loginfo(
        "nearest index (Python 0-based): %d, distance: %.12f",
        nearest_index,
        nearest_distance,
    )
    rospy.loginfo(
        "path length: %.12f",
        path_length(
            path,
            obstacle.Weight,
        ),
    )
    rospy.loginfo(
        "edge valid=%s reason=%s checked_states=%d",
        str(edge_valid),
        edge_detail.reason,
        edge_detail.numberOfCheckedStates,
    )
    rospy.loginfo(
        "path valid=%s reason=%s checked_edges=%d checked_states=%d",
        str(path_valid),
        path_report.reason,
        path_report.checkedEdges,
        path_report.numberOfCheckedStates,
    )

    if require_valid and (
        not edge_valid
        or not path_valid
    ):
        raise RuntimeError(
            "RRT path-function test failed: edge={}, path={}.".format(
                edge_detail.reason,
                path_report.reason,
            )
        )


if __name__ == "__main__":
    main()
