#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS 测试节点：构建环境并检查一个关节状态。

默认检查 cfg.qPlanningStart。由于真实 URDF 碰撞网格和现场环境可能不同，
默认只打印结果，不强制要求 valid。设置 require_valid=true 可作为回归门槛。
"""

from __future__ import absolute_import, division, print_function

import numpy as np
import rospy

from rrt_connect_planner import (
    e03_config,
    obstacle_create,
    rrt_state_valid,
)


def main():
    rospy.init_node("test_rrt_state_valid")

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

    q = np.asarray(
        rospy.get_param(
            "~q",
            cfg.qPlanningStart.tolist(),
        ),
        dtype=float,
    ).reshape(-1)

    is_valid, detail = rrt_state_valid(
        q,
        obstacle,
    )

    rospy.loginfo("q: %s", str(q.tolist()))
    rospy.loginfo("is_valid: %s", str(is_valid))
    rospy.loginfo("reason: %s", detail.reason)
    rospy.loginfo(
        "self_collision: %s",
        str(detail.selfCollision),
    )
    rospy.loginfo(
        "environment_collision: %s",
        str(detail.environmentCollision),
    )
    rospy.loginfo(
        "minimum_self_distance: %s",
        str(detail.minimumSelfDistance),
    )
    rospy.loginfo(
        "minimum_environment_distance: %s",
        str(detail.minimumEnvironmentDistance),
    )
    rospy.loginfo(
        "colliding_self_pairs: %s",
        str(detail.collidingSelfPairs),
    )
    rospy.loginfo(
        "colliding_environment_pairs: %s",
        str(detail.collidingEnvironmentPairs),
    )
    rospy.loginfo(
        "allowed_base_contacts_removed: %s",
        str(detail.allowedBaseContactPairsRemoved),
    )

    if require_valid and not is_valid:
        raise RuntimeError(
            "State validity test failed: {}".format(
                detail.reason
            )
        )


if __name__ == "__main__":
    main()
