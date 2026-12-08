#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS 测试节点：加载 E03 配置并构建 Pinocchio 碰撞环境。"""

from __future__ import absolute_import, division, print_function

import rospy

from rrt_connect_planner import (
    e03_config,
    obstacle_create,
)


def main():
    rospy.init_node("test_obstacle_create")

    mounting_mode = rospy.get_param(
        "~mounting_mode",
        "pedestal",
    )
    config_file = rospy.get_param(
        "~config_file",
        None,
    )

    cfg = e03_config(
        mounting_mode=mounting_mode,
        yaml_path=config_file,
        load_robot_model=True,
    )

    obstacle = obstacle_create(cfg)

    rospy.loginfo(
        "Obstacle environment created successfully."
    )
    rospy.loginfo(
        "robot geometries: %d",
        obstacle.robotGeometryCount,
    )
    rospy.loginfo(
        "environment objects: %d",
        len(obstacle.env),
    )
    rospy.loginfo(
        "environment names: %s",
        str(obstacle.environmentNames),
    )
    rospy.loginfo(
        "self pairs: %d",
        len(obstacle.selfPairIndices),
    )
    rospy.loginfo(
        "environment pairs: %d",
        len(obstacle.environmentPairIndices),
    )
    rospy.loginfo(
        "total collision pairs: %d",
        len(obstacle.geometryModel.collisionPairs),
    )
    rospy.loginfo(
        "allowed base bodies: %s",
        str(obstacle.allowedBaseContactBodies),
    )
    rospy.loginfo(
        "allowed base objects: %s",
        str(obstacle.allowedBaseContactObjects),
    )

    if obstacle.robotGeometryCount <= 0:
        raise RuntimeError(
            "Robot collision geometry is empty."
        )

    if (
        bool(cfg.collision.checkEnvironment)
        and len(obstacle.env) == 0
    ):
        raise RuntimeError(
            "Environment collision checking is enabled "
            "but no environment object was created."
        )


if __name__ == "__main__":
    main()
