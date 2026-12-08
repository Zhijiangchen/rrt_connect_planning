#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS 测试节点：加载配置并计算 qPlanningStart 的正运动学。"""

from __future__ import absolute_import, division, print_function

import numpy as np
import rospy

from rrt_connect_planner import e03_config, e03_fk


def main():
    rospy.init_node("test_e03_fk")

    mounting_mode = rospy.get_param(
        "~mounting_mode", "pedestal"
    )
    config_file = rospy.get_param(
        "~config_file", None
    )

    cfg = e03_config(
        mounting_mode=mounting_mode,
        yaml_path=config_file,
        load_robot_model=True,
    )

    q = np.asarray(
        rospy.get_param(
            "~q",
            cfg.qPlanningStart.tolist(),
        ),
        dtype=float,
    ).reshape(-1)

    result = e03_fk(cfg, q)

    rospy.loginfo("FK q: %s", str(result.q.tolist()))
    rospy.loginfo(
        "world position: %s",
        str(result.positionWorld.tolist()),
    )
    rospy.loginfo(
        "world RPY [roll,pitch,yaw]: %s",
        str(result.rpyWorld.tolist()),
    )
    rospy.loginfo(
        "base position: %s",
        str(result.positionBase.tolist()),
    )
    rospy.loginfo(
        "composition error: %.3e",
        result.compositionError,
    )

    if result.compositionError > 1.0e-9:
        raise RuntimeError("FK composition check failed.")


if __name__ == "__main__":
    main()
