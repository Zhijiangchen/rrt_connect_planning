# -*- coding: utf-8 -*-
"""
固定基座允许接触的安全快速碰撞准备器。

对应 MATLAB：prepare_collision_fast_mode.m

Pinocchio/HPP-FCL 已为每个 CollisionPair 保存机器人 body 与环境对象名称，
所以不需要复制机器人并删除基座几何。仍保留原 MATLAB 的全部启用前提，
并在参考构型比较“完整遍历”和“快速环境优先”结果，只有等价才启用。
"""
from __future__ import absolute_import, division, print_function

import copy
import numpy as np

from .collision_backend import collision_backend_check
from .config_node import ConfigNode


def _has_active_dynamic_environment(obstacle):
    if not hasattr(obstacle, "dynamic"):
        return False
    if bool(getattr(obstacle.dynamic, "active", False)):
        return True
    return bool(getattr(obstacle.dynamic, "env", []))


def _robot_name_exists(obstacle, name):
    name = str(name)
    model = obstacle.robot.model
    names = set(str(frame.name) for frame in model.frames)
    names.update(str(item) for item in model.names)
    names.update(str(item) for item in getattr(
        obstacle, "robotCollisionBodyNames", []))
    return name in names


def _body_fixed_to_root(obstacle, name):
    model = obstacle.robot.model
    name = str(name)
    if hasattr(model, "existFrame") and model.existFrame(name):
        frame = model.frames[int(model.getFrameId(name))]
        parent_joint = int(
            frame.parentJoint if hasattr(frame, "parentJoint") else frame.parent)
        return parent_joint == 0
    if name in [str(item) for item in model.names]:
        return int(model.getJointId(name)) == 0
    return False


def _signature(result):
    return (
        bool(result.success),
        bool(result.selfCollision),
        bool(result.environmentCollision),
        bool(result.safetyDistanceViolation),
    )


def prepare_collision_fast_mode(obstacle, q_reference):
    report = ConfigNode.from_mapping({
        "requested": False,
        "enabled": False,
        "reason": "",
        "referenceCheck": {},
        "allowedContactBodyName": "",
        "fixedBodyProxyCount": 0,
        "backendMode": "",
        "equivalenceCheck": {},
        "exceptionIdentifier": "",
        "exceptionMessage": "",
    })

    if hasattr(obstacle, "fastFixedBaseContact"):
        del obstacle.fastFixedBaseContact

    allowed_objects = list(getattr(
        obstacle, "allowedBaseContactObjects", []))
    if not allowed_objects:
        report.reason = "no_allowed_base_contacts"
        return obstacle, report

    report.requested = True
    if float(getattr(obstacle, "minimumDistance", 0.0)) > 0.0:
        report.reason = "minimum_distance_requires_exhaustive_mode"
        return obstacle, report
    if bool(getattr(obstacle, "computeMinimumDistances", False)):
        report.reason = "distance_reporting_requires_exhaustive_mode"
        return obstacle, report
    if _has_active_dynamic_environment(obstacle):
        report.reason = "dynamic_environment_active"
        return obstacle, report

    body_name = str(getattr(
        obstacle, "allowedBaseContactBodyName", "elfin_base_link"))
    report.allowedContactBodyName = body_name
    if not _robot_name_exists(obstacle, body_name):
        report.reason = "allowed_contact_body_not_found"
        return obstacle, report
    if not _body_fixed_to_root(obstacle, body_name):
        report.reason = "allowed_contact_body_is_not_fixed_to_robot_base"
        return obstacle, report

    q_reference = np.asarray(q_reference, dtype=float).reshape(-1)
    if (
        q_reference.size != int(obstacle.nq)
        or not np.all(np.isfinite(q_reference))
    ):
        report.reason = "invalid_reference_configuration"
        return obstacle, report

    # 强制完整遍历，但不计算距离。
    strict_view = copy.copy(obstacle)
    strict_view.fastEnvironmentFirst = False
    strict_view.computeMinimumDistances = False
    reference = collision_backend_check(q_reference, strict_view)
    report.referenceCheck = reference
    if not bool(reference.success):
        report.reason = "reference_backend_failed"
        return obstacle, report
    if (
        bool(reference.selfCollision)
        or bool(reference.environmentCollision)
        or bool(reference.safetyDistanceViolation)
    ):
        report.reason = "reference_configuration_invalid"
        return obstacle, report

    fast_data = ConfigNode.from_mapping({
        "enabled": True,
        "allowedContactBodyName": body_name,
        "allowedContactObjects": [str(item) for item in allowed_objects],
        "referenceConfiguration": q_reference.copy(),
        "originalEnvironmentObjectCount": len(obstacle.env),
        "fixedBodyProxyCount": 0,
        "environmentObjectCount": len(obstacle.env),
        "exactCombinedMode": True,
        "combinedSearchMode": True,
        "staticDualPassExact": True,
        "backendMode": "pinocchio_explicit_pair_filtering",
        "phase": str(getattr(obstacle, "phase", "")),
    })
    obstacle.fastFixedBaseContact = fast_data
    obstacle.fastEnvironmentFirst = True

    equivalent = collision_backend_check(q_reference, obstacle)
    report.equivalenceCheck = equivalent
    report.backendMode = fast_data.backendMode
    if _signature(equivalent) != _signature(reference):
        del obstacle.fastFixedBaseContact
        report.reason = "pinocchio_fast_backend_not_equivalent_at_reference"
        return obstacle, report

    report.enabled = True
    report.reason = "exact_pinocchio_pair_filter_mode_enabled"
    return obstacle, report


prepareCollisionFastMode = prepare_collision_fast_mode
