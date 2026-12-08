#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单个世界 TCP 目标完整在线规划测试。

对应用户上传的 MATLAB 测试：
    IK -> RRT/Portfolio -> Shortcut -> B-spline/安全回退
    -> 时间参数化 -> 固定控制周期 time/q/dq/ddq -> MAT 文件

规划计时不包含可选 GIF。测试默认使用 cfg 中统一的总时间、IK、RRT、
后处理和执行时间预算。实机使用时，必须把 q_start 替换为驱动反馈。
"""
from __future__ import absolute_import, division, print_function

import copy
import json
import os
import sys

import numpy as np
import rospy

from rrt_connect_planner import (
    collision_backend_check,
    e03_config,
    e03_fk,
    gif_create,
    obstacle_create,
    plan_world_target_rrt,
    pose_matrix_from_xyz_rpy,
    prepare_collision_fast_mode,
    prepare_rrt_parallel_pool,
    rrt_state_valid,
    rrt_validate_path,
    shutdown_rrt_parallel_pool,
    validate_world_frame_contract,
)


def _vector_param(name, default, length=3):
    value = np.asarray(rospy.get_param(name, default), dtype=float).reshape(-1)
    if value.size != int(length) or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain {} finite values.".format(name, length))
    return value


def _optional_path_param(name):
    value = str(rospy.get_param(name, "")).strip()
    return value if value else None


def _get(data, name, default=None):
    if data is None:
        return default
    if isinstance(data, dict):
        return data.get(name, default)
    return getattr(data, name, default)


def _audit_obstacle(obstacle):
    """构造只用于离线严格审计的配置副本。"""
    try:
        output = copy.deepcopy(obstacle)
    except Exception:
        output = obstacle.copy()
    fast = _get(output, "fastFixedBaseContact", None)
    if fast is not None:
        fast.enabled = False
    output.computeMinimumDistances = True
    return output


def _print_ik_attempts(plan_result):
    ik_report = _get(plan_result, "ik", None)
    attempts = _get(ik_report, "attempts", None)
    if not attempts:
        return
    print("\n========== IK candidate statistics ==========")
    for index, attempt in enumerate(attempts):
        q_value = _get(attempt, "q", None)
        if q_value is None or np.asarray(q_value).size == 0:
            print("IK {:02d}: no candidate, reason={}".format(index + 1, _get(attempt, "reason", "")))
            continue
        q_value = np.asarray(q_value, dtype=float).reshape(-1)
        approach = np.asarray(_get(attempt, "approachTilt", [np.nan, np.nan]), dtype=float).reshape(-1)
        if approach.size < 2:
            approach = np.asarray([np.nan, np.nan])
        print(
            "IK {:02d}: q1={:8.3f} deg, approach tilt=[{:+6.1f},{:+6.1f}] deg, "
            "tool roll={:+7.2f} deg, position error={:.3e} m, orientation error={:.3f} deg, "
            "limit={}, collision valid={}, reason={}".format(
                index + 1,
                np.rad2deg(q_value[0]),
                np.rad2deg(approach[0]),
                np.rad2deg(approach[1]),
                np.rad2deg(float(_get(attempt, "toolRoll", np.nan))),
                float(_get(attempt, "positionError", np.nan)),
                np.rad2deg(float(_get(attempt, "orientationError", np.nan))),
                int(bool(_get(attempt, "limitValid", False))),
                int(bool(_get(attempt, "stateValid", False))),
                _get(attempt, "reason", ""),
            )
        )


def _audit_failed_ik_candidates(plan_result, obstacle):
    attempts = _get(_get(plan_result, "ik", None), "attempts", None)
    if not attempts:
        return
    print("\n========== Strict audit of colliding IK candidates ==========")
    audit_obstacle = _audit_obstacle(obstacle)
    for index, attempt in enumerate(attempts):
        q_value = _get(attempt, "q", None)
        reason = str(_get(attempt, "reason", ""))
        should_audit = (
            q_value is not None
            and np.asarray(q_value).size > 0
            and bool(_get(attempt, "limitValid", False))
            and not bool(_get(attempt, "stateValid", False))
            and reason.startswith("invalid_state:")
        )
        if not should_audit:
            continue
        q_value = np.asarray(q_value, dtype=float).reshape(-1)
        audit = collision_backend_check(q_value, audit_obstacle)
        print("\nIK {:02d}, q1={:.3f} deg".format(index + 1, np.rad2deg(q_value[0])))
        print(
            "backend/self/environment/safety: {} / {} / {} / {}".format(
                int(bool(audit.success)),
                int(bool(audit.selfCollision)),
                int(bool(audit.environmentCollision)),
                int(bool(audit.safetyDistanceViolation)),
            )
        )
        self_pairs = _get(audit, "collidingSelfPairs", None)
        environment_pairs = _get(audit, "collidingEnvironmentPairs", None)
        if self_pairs:
            print("self-collision pairs: {}".format(self_pairs))
        if environment_pairs:
            print("environment-collision pairs: {}".format(environment_pairs))
        elif bool(audit.environmentCollision):
            print("environment collision detected but pair names were not resolved")


def _print_validation_report(report, title):
    if report is None:
        return
    print("\n========== {} ==========".format(title))
    print("reason: {}".format(_get(report, "reason", "")))
    print("timed out: {}".format(int(bool(_get(report, "timedOut", False)))))
    print(
        "checked edges: {} / {}".format(
            _get(report, "checkedEdges", 0), _get(report, "numberOfEdges", 0)
        )
    )
    print("failed edge index: {}".format(_get(report, "failedEdgeIndex", np.nan)))
    print("checked states: {}".format(_get(report, "numberOfCheckedStates", 0)))
    print("elapsed: {:.6f} s".format(float(_get(report, "elapsedTime", 0.0))))
    edge_detail = _get(report, "edgeDetail", None)
    if edge_detail:
        print("edge detail: {}".format(edge_detail))


def _print_failure_diagnostics(plan_result):
    trajectory_report = _get(plan_result, "trajectoryReport", None)
    if trajectory_report is None:
        return
    uniform_report = _get(trajectory_report, "resampleReport", None)
    if uniform_report is not None:
        print("\n========== Uniform control trajectory certificate ==========")
        print("uniform time: {}".format(int(bool(_get(uniform_report, "isUniformTime", False)))))
        print(
            "position/velocity/acceleration: {} / {} / {}".format(
                int(bool(_get(uniform_report, "positionFeasible", False))),
                int(bool(_get(uniform_report, "velocityFeasible", False))),
                int(bool(_get(uniform_report, "accelerationFeasible", False))),
            )
        )
        print(
            "collision/boundary: {} / {}".format(
                int(bool(_get(uniform_report, "collisionFree", False))),
                int(bool(_get(uniform_report, "boundaryConditionsSatisfied", False))),
            )
        )
        print("source grid reused: {}".format(int(bool(_get(uniform_report, "sourceGridReused", False)))))
        print(
            "B-spline collision certificate reused: {}".format(
                int(bool(_get(uniform_report, "collisionCertificateReused", False)))
            )
        )
        _print_validation_report(_get(uniform_report, "collisionReport", None), "Uniform collision report")
    _print_validation_report(_get(trajectory_report, "rawPathValidation", None), "Raw path strict validation")


def _print_rrt_statistics(plan_result):
    info = _get(plan_result, "rrtInfo", None)
    if info is None:
        return
    print("\n========== Adaptive RRT statistics ==========")
    print(
        "goal roots/connected goal: {} / {}".format(
            _get(info, "numberOfGoalRoots", 0), _get(info, "connectedGoalIndex", np.nan)
        )
    )
    print(
        "start/goal/total nodes: {} / {} / {}".format(
            _get(info, "startTreeNodes", 0),
            _get(info, "goalTreeNodes", 0),
            _get(info, "totalTreeNodes", 0),
        )
    )
    print("direct-edge local timeouts: {}".format(_get(info, "directEdgeTimeouts", 0)))
    print(
        "root/guide/opposite/repair/informed/global samples: {} / {} / {} / {} / {} / {}".format(
            _get(info, "rootBiasSamples", 0),
            _get(info, "guideSamples", 0),
            _get(info, "oppositeTreeSamples", 0),
            _get(info, "boundaryRepairSamples", 0),
            _get(info, "informedSamples", 0),
            _get(info, "uniformSamples", 0),
        )
    )
    print("low-discrepancy samples: {}".format(_get(info, "lowDiscrepancySamples", 0)))
    print(
        "bridge attempts/accepted: {} / {}".format(
            _get(info, "trueBridgeAttempts", 0), _get(info, "trueBridgeSamples", 0)
        )
    )
    print(
        "dynamic-domain rejected/restricted: {} / {}".format(
            _get(info, "dynamicDomainRejectedSamples", 0),
            _get(info, "dynamicDomainRestrictedNodes", 0),
        )
    )
    print(
        "adaptive-step reductions/duplicates: {} / {}".format(
            _get(info, "adaptiveStepReductions", 0),
            _get(info, "duplicateNodesRejected", 0),
        )
    )
    print("minimum tree distance: {:.6f}".format(float(_get(info, "minimumTreeDistance", np.inf))))
    print(
        "start/goal extent: {:.6f} / {:.6f}".format(
            float(_get(info, "startTreeExtent", 0.0)),
            float(_get(info, "goalTreeExtent", 0.0)),
        )
    )
    print("remaining repair candidates: {}".format(_get(info, "repairQueueRemaining", 0)))
    failure_counts = _get(info, "edgeFailureCounts", None)
    if failure_counts is not None:
        print(
            "edge failures self/environment/safety/limit/backend/other: {} / {} / {} / {} / {} / {}".format(
                _get(failure_counts, "selfCollision", 0),
                _get(failure_counts, "environmentCollision", 0),
                _get(failure_counts, "safetyDistanceViolation", 0),
                _get(failure_counts, "jointLimitViolation", 0),
                _get(failure_counts, "backendFailure", 0),
                _get(failure_counts, "other", 0),
            )
        )
    print("failure reason: {}".format(_get(info, "failureReason", "")))


def _run_direct_path_audit(plan_result, obstacle, cfg):
    q_goal = np.asarray(_get(plan_result, "qGoal", []), dtype=float).reshape(-1)
    if q_goal.size == 0:
        return
    diagnostic_obstacle, _ = prepare_collision_fast_mode(obstacle, plan_result.qStart)
    direct_free, direct_report = rrt_validate_path(
        np.vstack((np.asarray(plan_result.qStart), q_goal)),
        diagnostic_obstacle,
        float(cfg.diagnostics.directPathAuditTime),
    )
    print("\n========== Start-goal direct-path audit ==========")
    print("direct path collision-free: {}".format(int(bool(direct_free))))
    print("reason: {}".format(_get(direct_report, "reason", "")))
    edge_detail = _get(direct_report, "edgeDetail", None)
    if direct_free or edge_detail is None:
        return
    failed_configuration = np.asarray(_get(edge_detail, "failedConfiguration", []), dtype=float).reshape(-1)
    print("failed interpolation alpha: {:.6f}".format(float(_get(edge_detail, "failedAlpha", np.nan))))
    if failed_configuration.size:
        print("first failed q: {} deg".format(np.array2string(np.rad2deg(failed_configuration), precision=5)))
        audit = collision_backend_check(failed_configuration, _audit_obstacle(obstacle))
        print("\n========== First failed configuration audit ==========")
        print("backend success: {}".format(int(bool(audit.success))))
        print("self collision: {}".format(int(bool(audit.selfCollision))))
        print("environment collision: {}".format(int(bool(audit.environmentCollision))))
        print("safety violation: {}".format(int(bool(audit.safetyDistanceViolation))))
        pairs = _get(audit, "collidingEnvironmentPairs", None)
        if pairs:
            print("robot/environment pairs: {}".format(pairs))


def _plain_value(value, depth=0):
    """把 ConfigNode/NumPy/对象转换成 scipy.io.savemat 可接受的数据。"""
    if depth > 10:
        return str(value)
    if value is None:
        return np.zeros((0, 0), dtype=float)
    if isinstance(value, (str, bytes, bool, int, float, np.number)):
        return value
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return {str(key): _plain_value(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return np.asarray([_plain_value(item, depth + 1) for item in value], dtype=object)
    if hasattr(value, "to_dict"):
        return _plain_value(value.to_dict(), depth + 1)
    if hasattr(value, "__dict__"):
        return _plain_value(vars(value), depth + 1)
    return str(value)


def _save_control_reference(output_file, plan_result, q_start, target_xyz, target_rpy, target_transform):
    try:
        from scipy.io import savemat
    except ImportError:
        raise ImportError("SciPy is required to write the MATLAB .mat control reference.")

    output_file = os.path.abspath(os.path.expanduser(output_file))
    folder = os.path.dirname(output_file)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)

    time_vector = np.asarray(plan_result.time, dtype=float).reshape(-1)
    q = np.asarray(plan_result.q, dtype=float)
    dq = np.asarray(plan_result.dq, dtype=float)
    ddq = np.asarray(plan_result.ddq, dtype=float)
    payload = {
        "time": time_vector,
        "q": q,
        "dq": dq,
        "ddq": ddq,
        # Python cannot construct a MATLAB timeseries object directly.
        # These structs preserve the same Time/Data/Name content for loading.
        "qDesiredRef": {"Time": time_vector, "Data": q, "Name": "qDesiredRef"},
        "dqDesiredRef": {"Time": time_vector, "Data": dq, "Name": "dqDesiredRef"},
        "ddqDesiredRef": {"Time": time_vector, "Data": ddq, "Name": "ddqDesiredRef"},
        "qStart": np.asarray(q_start, dtype=float),
        "targetXYZWorld": np.asarray(target_xyz, dtype=float),
        "targetRPYWorld": np.asarray(target_rpy, dtype=float),
        "TWorldTCPGoal": np.asarray(target_transform, dtype=float),
        "planResult": _plain_value(plan_result),
    }
    savemat(output_file, payload, do_compression=True, long_field_names=True)
    return output_file


def main():
    rospy.init_node("test_single_world_target_trajectory", anonymous=False)

    mounting_mode = str(rospy.get_param("~mounting_mode", "pedestal"))
    base_xyz = _vector_param("~base_xyz_world", [0.0, 0.0, 0.0])
    base_rpy_deg = _vector_param("~base_rpy_deg", [0.0, 0.0, 0.0])
    target_xyz = _vector_param("~target_xyz_world", [0.5, 0.0, 0.35])
    target_rpy_deg = _vector_param("~target_rpy_deg", [0.0, 90.0, 0.0])
    use_current_orientation = bool(rospy.get_param("~use_current_orientation", False))
    run_extended_diagnostics = bool(rospy.get_param("~run_extended_diagnostics", False))
    create_gif = bool(rospy.get_param("~create_gif", False))
    output_file = str(rospy.get_param("~output_file", os.path.join(os.getcwd(), "e03_rrt_control_reference.mat")))
    gif_file = str(rospy.get_param("~gif_file", os.path.join(os.getcwd(), "single_world_target.gif")))

    cfg = e03_config(
        mounting_mode=mounting_mode,
        base_xyz_world=base_xyz,
        base_rpy_world=np.deg2rad(base_rpy_deg),
        yaml_path=_optional_path_param("~config_file"),
        urdf_path=_optional_path_param("~urdf_file"),
        load_robot_model=True,
    )

    if bool(cfg.rrt.useParallelPortfolio):
        pool_report = prepare_rrt_parallel_pool(int(cfg.rrt.portfolioWorkerCount))
    else:
        pool_report = {
            "available": False,
            "created": False,
            "workerCount": 0,
            "reason": "parallel_portfolio_disabled",
        }

    obstacle = obstacle_create(cfg)
    print("configuration version: {}".format(cfg.version))
    print(
        "time budgets total/IK/RRT/post = {:.1f} / {:.1f} / {:.1f} / {:.1f} s".format(
            float(cfg.planning.totalTime),
            float(cfg.planning.ikTime),
            float(cfg.planning.rrtTime),
            float(cfg.planning.postProcessTime),
        )
    )
    print(
        "IK seeds/attempts/goal candidates = {} / {} / {}".format(
            int(cfg.ik.maxSeedConfigurations), int(cfg.ik.maxAttempts), int(cfg.ik.maxGoalCandidates)
        )
    )
    print("parallel pool: {}".format(pool_report))

    # 实机时必须把这里替换为驱动反馈的当前关节角。
    q_start = np.asarray(cfg.qPlanningStart, dtype=float).reshape(-1)
    start_valid, start_detail = rrt_state_valid(q_start, obstacle)
    if not start_valid:
        raise RuntimeError(
            "Current q_start is invalid: {}. Use real collision-free joint feedback.".format(
                _get(start_detail, "reason", "unknown")
            )
        )

    validate_world_frame_contract(cfg, obstacle, q_start)
    start_fk = e03_fk(cfg, q_start)
    target_rpy = np.asarray(start_fk.rpyWorld if use_current_orientation else np.deg2rad(target_rpy_deg), dtype=float)
    target_transform = pose_matrix_from_xyz_rpy(target_xyz, target_rpy)

    plan_result = plan_world_target_rrt(cfg, obstacle, q_start, target_transform, {})
    options = plan_result.options
    if not (
        float(options.maxComputationTime) == float(cfg.planning.totalTime)
        and float(options.ikTimeBudget) == float(cfg.planning.ikTime)
        and float(options.rrtTimeBudget) == float(cfg.planning.rrtTime)
    ):
        raise AssertionError("plan_world_target_rrt did not use the unified configuration budgets")

    _print_ik_attempts(plan_result)
    if run_extended_diagnostics:
        _audit_failed_ik_candidates(plan_result, obstacle)

    print("\n---------------- Single world-target online plan ----------------")
    print("target world position: {} m".format(np.array2string(target_xyz, precision=5)))
    print("result: {}".format(plan_result.reason))
    print("computation time: {:.3f} s".format(float(plan_result.computationTime)))
    print(
        "within {:.1f} s target: {}".format(
            float(cfg.planning.totalTime), int(bool(plan_result.withinComputationTimeTarget))
        )
    )

    if not bool(plan_result.success):
        _print_failure_diagnostics(plan_result)
        _print_rrt_statistics(plan_result)
        if run_extended_diagnostics:
            _run_direct_path_audit(plan_result, obstacle, cfg)
        dependency_error = str(_get(plan_result, "dependencyError", ""))
        if dependency_error:
            print("missing dependency detail: {}".format(dependency_error))
        raise RuntimeError("Single-target trajectory planning failed: {}".format(plan_result.reason))

    _print_rrt_statistics(plan_result)

    time_vector = np.asarray(plan_result.time, dtype=float).reshape(-1)
    q = np.asarray(plan_result.q, dtype=float)
    dq = np.asarray(plan_result.dq, dtype=float)
    ddq = np.asarray(plan_result.ddq, dtype=float)
    sample_time = float(plan_result.options.sampleTime)
    if time_vector.size < 2:
        raise AssertionError("trajectory must contain at least two time samples")
    time_step_error = float(np.max(np.abs(np.diff(time_vector) - sample_time)))
    if time_step_error > 1.0e-9:
        raise AssertionError("output time is not on the fixed control grid")
    if q.shape[0] != time_vector.size or q.shape != dq.shape or q.shape != ddq.shape:
        raise AssertionError("time/q/dq/ddq dimensions are inconsistent")

    print("goal joint angle: {} deg".format(np.array2string(np.rad2deg(plan_result.qGoal), precision=5)))
    if hasattr(plan_result.ik, "selectedApproachTilt"):
        print(
            "selected approach tilt [Y,X]: {} deg".format(
                np.array2string(np.rad2deg(plan_result.ik.selectedApproachTilt), precision=5)
            )
        )
        print("selected tool roll: {:.3f} deg".format(np.rad2deg(plan_result.ik.selectedToolRoll)))
        print(
            "orientation deviation: {:.3f} deg".format(
                np.rad2deg(plan_result.ik.selectedOrientationDeviation)
            )
        )

    shortcut = _get(plan_result, "shortcutReport", None)
    if shortcut is not None:
        print("\n========== Shortcut statistics ==========")
        print(
            "systematic/random/total attempts: {} / {} / {}".format(
                _get(shortcut, "systematicAttempts", 0),
                _get(shortcut, "randomAttempts", 0),
                _get(shortcut, "attempts", 0),
            )
        )
        print(
            "nodes: {} -> {}, reduction={:.2f}%".format(
                _get(shortcut, "rawNodeCount", 0),
                _get(shortcut, "shortNodeCount", 0),
                100.0 * float(_get(shortcut, "nodeReductionRatio", 0.0)),
            )
        )
        print(
            "weighted length: {:.6f} -> {:.6f}, reduction={:.2f}%".format(
                float(_get(shortcut, "rawLength", 0.0)),
                float(_get(shortcut, "shortLength", 0.0)),
                100.0 * float(_get(shortcut, "lengthReductionRatio", 0.0)),
            )
        )
        print("timed out: {}".format(int(bool(_get(shortcut, "timedOut", False)))))
        print("edge timeouts: {}".format(_get(shortcut, "edgeTimeouts", 0)))
        if _get(shortcut, "strictCertifiedEdgeCount", None) is not None:
            print(
                "strict certified edges: {} / {}".format(
                    _get(shortcut, "strictCertifiedEdgeCount", 0),
                    _get(shortcut, "totalEdgeCount", 0),
                )
            )

    print("trajectory duration: {:.3f} s".format(time_vector[-1]))
    print("control period: {:.6f} s".format(sample_time))
    print("trajectory samples: {}".format(time_vector.size))
    print("maximum time-grid error: {:.3e} s".format(time_step_error))

    saved_file = _save_control_reference(
        output_file, plan_result, q_start, target_xyz, target_rpy, target_transform
    )
    print("control reference saved: {}".format(saved_file))

    if create_gif:
        default_view_angle = np.asarray(cfg.visualization.viewAngle, dtype=float).reshape(-1)
        if default_view_angle.size != 2:
            default_view_angle = np.asarray([-45.0, 25.0], dtype=float)
        gif_view_azimuth = float(rospy.get_param("~gif_view_azimuth", float(default_view_angle[0])))
        gif_view_elevation = float(rospy.get_param("~gif_view_elevation", float(default_view_angle[1])))
        gif_options = {
            "frameRate": float(cfg.visualization.frameRate),
            "maxAnimationJointStep": float(cfg.visualization.maxAnimationJointStep),
            "viewAngle": [gif_view_azimuth, gif_view_elevation],
            "livePause": bool(cfg.visualization.livePause),
            "showEnvironment": True,
            "showWorkspaceEnvelope": bool(rospy.get_param("~gif_show_workspace_envelope", True)),
            "showHarvestWorkspace": bool(rospy.get_param("~gif_show_harvest_workspace", True)),
            "viewMode": str(rospy.get_param("~gif_view_mode", "global")),
            "globalSceneMarginRatio": float(rospy.get_param("~gif_global_scene_margin_ratio", 0.10)),
            "showWindow": bool(rospy.get_param("~gif_show_window", False)),
            "gifFile": os.path.abspath(os.path.expanduser(gif_file)),
        }
        generated_gif, _ = gif_create(
            cfg, obstacle, plan_result.rawPath, plan_result.finalPath, gif_options
        )
        print("GIF saved: {}".format(generated_gif))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        rospy.logerr("Single-world-target integration test failed: %s", str(exc))
        raise
    finally:
        try:
            shutdown_rrt_parallel_pool(wait=False)
        except Exception:
            pass
