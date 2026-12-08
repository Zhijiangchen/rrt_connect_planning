#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通过 MoveIt `/compute_ik` 调用 IKFast 插件。"""
from __future__ import absolute_import, division, print_function

import numpy as np


class MoveItIKFastServiceSolver(object):
    """
    满足 inverse_kinematics.py 的解析求解器签名：
        solver(T_base_tcp, initial_guess=None, cfg=None) -> N x nq

    IKFast 默认针对 URDF 法兰生成；本类自动把 TCP 目标转换为法兰目标。
    """

    def __init__(
        self,
        cfg,
        service_name="/compute_ik",
        planning_group="manipulator",
        base_link=None,
        tip_link=None,
        service_wait_timeout=5.0,
        solve_timeout=0.05,
        avoid_collisions=False,
    ):
        if cfg is None:
            raise ValueError("cfg is required for MoveItIKFastServiceSolver.")
        self.cfg = cfg
        self.service_name = str(service_name)
        self.planning_group = str(planning_group)
        self.base_link = str(base_link if base_link is not None else cfg.baseName)
        self.tip_link = str(tip_link if tip_link is not None else cfg.flangeName)
        self.service_wait_timeout = float(service_wait_timeout)
        self.solve_timeout = float(solve_timeout)
        self.avoid_collisions = bool(avoid_collisions)
        self._service = None
        self._flange_m_tcp = None

    def _connect(self):
        if self._service is not None:
            return
        import rospy
        from moveit_msgs.srv import GetPositionIK
        rospy.wait_for_service(self.service_name, timeout=self.service_wait_timeout)
        self._service = rospy.ServiceProxy(
            self.service_name, GetPositionIK, persistent=True)

    def _fixed_flange_tcp(self, cfg):
        if self._flange_m_tcp is None:
            q = np.asarray(cfg.qHome, dtype=float).reshape(-1)
            model_m_flange = cfg.robot.frame_placement(q, cfg.flangeName)
            model_m_tcp = cfg.robot.frame_placement(q, cfg.eeName)
            self._flange_m_tcp = model_m_flange.inverse() * model_m_tcp
        return self._flange_m_tcp

    @staticmethod
    def _quaternion(rotation):
        rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
        trace = float(np.trace(rotation))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            quat = np.asarray([
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
                0.25 * scale,
            ])
        else:
            index = int(np.argmax(np.diag(rotation)))
            if index == 0:
                scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
                quat = np.asarray([
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                ])
            elif index == 1:
                scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
                quat = np.asarray([
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                ])
            else:
                scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
                quat = np.asarray([
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                ])
        return quat / np.linalg.norm(quat)

    def __call__(self, t_base_tcp, initial_guess=None, cfg=None):
        if cfg is None:
            cfg = self.cfg
        self._connect()
        import pinocchio as pin
        import rospy
        from moveit_msgs.srv import GetPositionIKRequest

        transform = np.asarray(t_base_tcp, dtype=float).reshape(4, 4)
        base_m_tcp = pin.SE3(transform[:3, :3], transform[:3, 3])
        base_m_flange = base_m_tcp * self._fixed_flange_tcp(cfg).inverse()

        request = GetPositionIKRequest()
        request.ik_request.group_name = self.planning_group
        request.ik_request.ik_link_name = self.tip_link
        request.ik_request.avoid_collisions = self.avoid_collisions
        request.ik_request.timeout = rospy.Duration.from_sec(self.solve_timeout)
        request.ik_request.pose_stamped.header.frame_id = self.base_link
        request.ik_request.pose_stamped.header.stamp = rospy.Time.now()

        p = np.asarray(base_m_flange.translation).reshape(3)
        q = self._quaternion(base_m_flange.rotation)
        pose = request.ik_request.pose_stamped.pose
        pose.position.x, pose.position.y, pose.position.z = map(float, p)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)

        seed = np.asarray(
            cfg.qHome if initial_guess is None else initial_guess,
            dtype=float,
        ).reshape(-1)
        request.ik_request.robot_state.joint_state.name = [str(n) for n in cfg.jointNames]
        request.ik_request.robot_state.joint_state.position = [float(v) for v in seed]

        response = self._service(request)
        if int(response.error_code.val) != 1:
            return np.zeros((0, int(cfg.nq)), dtype=float)

        values = dict(zip(
            response.solution.joint_state.name,
            response.solution.joint_state.position,
        ))
        if not all(str(name) in values for name in cfg.jointNames):
            return np.zeros((0, int(cfg.nq)), dtype=float)
        return np.asarray(
            [[values[str(name)] for name in cfg.jointNames]],
            dtype=float,
        )


def make_moveit_ikfast_solver(cfg):
    return MoveItIKFastServiceSolver(
        cfg,
        service_name=getattr(cfg.ik, "analyticalMoveItService", "/compute_ik"),
        planning_group=getattr(cfg.ik, "analyticalMoveItPlanningGroup", "manipulator"),
        base_link=getattr(cfg.ik, "analyticalIKFastBaseLink", cfg.baseName),
        tip_link=getattr(cfg.ik, "analyticalIKFastTipLink", cfg.flangeName),
        service_wait_timeout=getattr(cfg.ik, "analyticalServiceWaitTimeout", 5.0),
        solve_timeout=getattr(cfg.ik, "analyticalServiceSolveTimeout", 0.05),
    )
