#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS 测试节点：先由已知关节角生成目标 FK，再用 Pinocchio IK 求回关节解。

默认 initialGuess 等于已知关节角，用于先验证坐标系、接口、权重顺序和
结果字段。完成基础测试后，可通过 launch 参数 initial_guess 改成其他姿态，
测试非平凡收敛。
"""

from __future__ import absolute_import, division, print_function

import numpy as np
import rospy

from rrt_connect_planner import (
    e03_config,
    e03_fk,
    e03_ik,
)


def main():
    rospy.init_node("test_e03_ik")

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

    q_target = np.asarray(
        rospy.get_param(
            "~q_target",
            cfg.qPlanningStart.tolist(),
        ),
        dtype=float,
    ).reshape(-1)

    initial_guess = np.asarray(
        rospy.get_param(
            "~initial_guess",
            q_target.tolist(),
        ),
        dtype=float,
    ).reshape(-1)

    target_fk = e03_fk(cfg, q_target)

    q_solution, result = e03_ik(
        cfg,
        target_fk.TWorldTCP,
        {
            "initialGuess": initial_guess,
            "stateValidityCallback": None,
        },
    )

    rospy.loginfo("IK success: %s", str(result.success))
    rospy.loginfo("IK reason: %s", result.reason)
    rospy.loginfo("target q: %s", str(q_target.tolist()))
    rospy.loginfo("solution q: %s", str(q_solution.tolist()))
    rospy.loginfo(
        "position error: %.6e m",
        result.positionError,
    )
    rospy.loginfo(
        "orientation error: %.6e rad",
        result.orientationError,
    )
    rospy.loginfo(
        "attempts: %d, unique candidates: %d",
        result.attemptedPairs,
        result.uniqueCollisionFreeCount,
    )
    rospy.loginfo(
        "analytical available=%s, used=%s, message=%s",
        str(result.analyticalIKAvailable),
        str(result.analyticalIKUsed),
        result.analyticalFailureMessage,
    )

    if not result.success:
        raise RuntimeError(
            "IK test failed: {}".format(result.reason)
        )


if __name__ == "__main__":
    main()
