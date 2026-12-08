#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS 测试节点：检查 world/base/TCP/环境坐标契约。"""

from __future__ import absolute_import, division, print_function

import rospy

from rrt_connect_planner import (
    e03_config,
    obstacle_create,
    validate_world_frame_contract,
)


def main():
    rospy.init_node(
        "test_world_frame_contract"
    )

    cfg = e03_config(
        mounting_mode=rospy.get_param(
            "~mounting_mode",
            "pedestal",
        ),
        yaml_path=rospy.get_param(
            "~config_file",
            None,
        ),
        load_robot_model=True,
    )
    obstacle = obstacle_create(cfg)

    report = validate_world_frame_contract(
        cfg,
        obstacle,
        q_test=cfg.qHome,
        print_summary=True,
    )

    rospy.loginfo(
        "world-model error: %.3e",
        report.worldModelTransformError,
    )
    rospy.loginfo(
        "world-base error: %.3e",
        report.baseTransformError,
    )
    rospy.loginfo(
        "FK composition error: %.3e",
        report.fkCompositionError,
    )
    rospy.loginfo(
        "environment names: %s",
        str(report.environmentNames),
    )


if __name__ == "__main__":
    main()
