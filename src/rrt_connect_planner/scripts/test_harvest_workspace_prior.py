#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS 测试节点：运行采摘区域先验。

当前 check_goal_workspace.m 尚未转换，因此默认会明确报告缺失依赖。
该脚本在下一步补齐 workspace checker 后无需修改。
"""

from __future__ import absolute_import, division, print_function

import rospy

from rrt_connect_planner import (
    MissingPlannerDependency,
    assess_harvest_workspace_prior,
    e03_config,
    obstacle_create,
)


def main():
    rospy.init_node(
        "test_harvest_workspace_prior"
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

    try:
        report = assess_harvest_workspace_prior(
            cfg,
            obstacle,
        )
    except MissingPlannerDependency as exc:
        rospy.logerr(str(exc))
        return

    rospy.loginfo(
        "samples: %d",
        report.numberOfSamples,
    )
    rospy.loginfo(
        "geometry coverage: %.4f",
        report.geometryCoverage,
    )
    rospy.loginfo(
        "bounded IK coverage: %.4f",
        report.boundedIKCoverage,
    )
    rospy.loginfo(
        "suggested base xyz: %s",
        str(
            report.suggestedBaseXYZWorld.tolist()
        ),
    )


if __name__ == "__main__":
    main()
