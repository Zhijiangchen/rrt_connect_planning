#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
加载并检查完整 E03 参数配置。

该节点只做配置/模型验收，不执行规划，不向真实机械臂发送命令。
"""

from __future__ import absolute_import, division, print_function

import json

import rospy

from rrt_connect_planner.e03_config import (
    config_summary,
    e03_config,
)


def main():
    rospy.init_node("test_e03_config")

    config_file = rospy.get_param("~config_file", "")
    if not config_file:
        config_file = None

    mounting_mode = rospy.get_param("~mounting_mode", "")
    if not mounting_mode:
        mounting_mode = None

    base_xyz_world = rospy.get_param("~base_xyz_world", [])
    if len(base_xyz_world) == 0:
        base_xyz_world = None

    base_rpy_world = rospy.get_param("~base_rpy_world", [])
    if len(base_rpy_world) == 0:
        base_rpy_world = None

    urdf_path = rospy.get_param("~urdf_path", "")
    if not urdf_path:
        urdf_path = None

    load_robot_model = bool(
        rospy.get_param("~load_robot_model", True)
    )

    cfg = e03_config(
        mounting_mode=mounting_mode,
        base_xyz_world=base_xyz_world,
        base_rpy_world=base_rpy_world,
        yaml_path=config_file,
        urdf_path=urdf_path,
        load_robot_model=load_robot_model,
        validate=True,
    )

    rospy.loginfo(
        "E03 configuration loaded successfully:\n%s",
        json.dumps(
            config_summary(cfg),
            indent=2,
            sort_keys=True,
        ),
    )

    if cfg.robot is not None:
        q_start = cfg.qPlanningStart
        world_m_tcp = cfg.robot.world_frame_placement(
            q_start,
            cfg.eeName,
        )

        rospy.loginfo(
            "Planning-start TCP position in world: %s",
            str(world_m_tcp.translation.tolist()),
        )
        rospy.loginfo(
            "Planning-start TCP rotation in world:\n%s",
            str(world_m_tcp.rotation),
        )


if __name__ == "__main__":
    main()
