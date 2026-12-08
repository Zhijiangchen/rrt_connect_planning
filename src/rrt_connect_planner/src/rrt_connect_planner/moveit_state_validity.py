# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import rospy

from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity, GetStateValidityRequest
from sensor_msgs.msg import JointState


class MoveItStateValidityChecker(object):
    def __init__(self, service_name, group_name, joint_names,
                 wait_timeout):
        self.service_name = service_name
        self.group_name = group_name
        self.joint_names = list(joint_names)

        rospy.loginfo(
            "Waiting for MoveIt state-validity service: %s",
            self.service_name,
        )
        rospy.wait_for_service(
            self.service_name,
            timeout=float(wait_timeout),
        )
        self._service = rospy.ServiceProxy(
            self.service_name,
            GetStateValidity,
            persistent=True,
        )

    def __call__(self, positions):
        request = GetStateValidityRequest()
        request.group_name = self.group_name

        joint_state = JointState()
        joint_state.header.stamp = rospy.Time.now()
        joint_state.name = list(self.joint_names)
        joint_state.position = [float(value) for value in positions]

        robot_state = RobotState()
        robot_state.joint_state = joint_state
        request.robot_state = robot_state

        try:
            response = self._service(request)
            return bool(response.valid)
        except rospy.ServiceException as exc:
            rospy.logerr_throttle(
                1.0,
                "MoveIt state-validity call failed: %s",
                str(exc),
            )
            return False
