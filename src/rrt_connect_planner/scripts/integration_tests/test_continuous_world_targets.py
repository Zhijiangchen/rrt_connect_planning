#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
五个连续世界 TCP 目标的完整规划与单个障碍可见 GIF 集成测试。

对应 MATLAB：
    test_RRT_continuous_world_targets.m

每一段都独立执行完整链路：
    精确 IK
      -> RRT-Connect / 可选 Portfolio
      -> Shortcut
      -> C2 三次 B 样条
      -> TOPP-RA
      -> 固定控制周期均匀重采样

随后把五段 time/q/dq/ddq 连续拼接，严格复检整条组合关节轨迹，
计算每个世界目标的位置误差，并用一个 GIF 显示全部路径和规划障碍物。

重要：
    - 每段规划时间预算仍由 cfg 统一给出；
    - GIF 生成不属于任一段规划计时；
    - 实机使用时必须把 q_start 替换为驱动器反馈的当前关节角；
    - 默认安装位姿、五个目标和目标姿态与用户 MATLAB 测试一致。
"""
from __future__ import absolute_import, division, print_function

import os

import numpy as np
import rospy

from rrt_connect_planner import (
    e03_config,
    e03_fk,
    gif_create,
    obstacle_create,
    plan_world_target_rrt,
    pose_matrix_from_xyz_rpy,
    prepare_rrt_parallel_pool,
    rrt_state_valid,
    rrt_validate_path,
    shutdown_rrt_parallel_pool,
    validate_world_frame_contract,
)


def _optional_path_param(name):
    value = str(rospy.get_param(name, "")).strip()
    return value if value else None


def _vector_param(name, default, length=3):
    value = np.asarray(rospy.get_param(name, default), dtype=float).reshape(-1)
    if value.size != int(length) or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain {} finite values.".format(name, length))
    return value


def _matrix_param(name, default, columns=3):
    value = np.asarray(rospy.get_param(name, default), dtype=float)
    if value.ndim == 1:
        if value.size % int(columns) != 0:
            raise ValueError("{} cannot be reshaped to N x {}.".format(name, columns))
        value = value.reshape(-1, int(columns))
    if value.ndim != 2 or value.shape[1] != int(columns):
        raise ValueError("{} must be an N x {} matrix.".format(name, columns))
    if value.shape[0] < 1 or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain at least one finite row.".format(name))
    return value


def _append_without_duplicate(combined, segment, tolerance=1.0e-10):
    """对应 MATLAB appendWithoutDuplicate。"""
    combined = np.asarray(combined, dtype=float)
    segment = np.asarray(segment, dtype=float)

    if segment.size == 0:
        return combined.copy()
    if segment.ndim == 1:
        segment = segment.reshape(1, -1)
    if combined.ndim == 1:
        combined = combined.reshape(1, -1)
    if combined.shape[1] != segment.shape[1]:
        raise ValueError("combined and segment column counts differ.")

    if np.max(np.abs(combined[-1, :] - segment[0, :])) <= float(tolerance):
        segment = segment[1:, :]
    if segment.shape[0] == 0:
        return combined.copy()
    return np.vstack((combined, segment))


def _get(data, name, default=None):
    if data is None:
        return default
    if isinstance(data, dict):
        return data.get(name, default)
    return getattr(data, name, default)


def _plain_value(value, depth=0):
    """转换为 scipy.io.savemat 可接受的值，跳过 C++ 运行时对象。"""
    if depth > 12:
        return str(type(value).__name__)
    if value is None:
        return np.zeros((0, 0), dtype=float)
    if isinstance(value, (str, bytes, bool, int, float, np.number)):
        return value
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            if str(key) in ("robot", "geometryModel", "geometryData", "model", "data"):
                continue
            output[str(key)] = _plain_value(item, depth + 1)
        return output
    if isinstance(value, (list, tuple)):
        return np.asarray([_plain_value(item, depth + 1) for item in value], dtype=object)
    if hasattr(value, "to_dict"):
        return _plain_value(value.to_dict(), depth + 1)
    # Pinocchio/HPP-FCL 等 C++ 绑定不应递归写入 MAT。
    module_name = str(getattr(type(value), "__module__", ""))
    if "pinocchio" in module_name or "hppfcl" in module_name or "coal" in module_name:
        return str(type(value).__name__)
    if hasattr(value, "__dict__"):
        return _plain_value(vars(value), depth + 1)
    return str(value)


def _obstacle_snapshot(obstacle):
    objects = []
    for environment_object in getattr(obstacle, "env", []):
        item = {
            "name": str(_get(environment_object, "name", "")),
            "type": str(_get(environment_object, "type", "box")),
            "planningSize": np.asarray(
                _get(environment_object, "planningSize", np.zeros(3)), dtype=float
            ).reshape(-1),
            "TWorldObject": np.asarray(
                _get(environment_object, "TWorldObject", np.eye(4)), dtype=float
            ).reshape(4, 4),
        }
        objects.append(item)
    return {
        "checkSelfCollision": bool(_get(obstacle, "checkSelfCollision", False)),
        "checkEnvironment": bool(_get(obstacle, "checkEnvironment", False)),
        "minimumDistance": float(_get(obstacle, "minimumDistance", 0.0)),
        "maxJointStep": float(_get(obstacle, "maxJointStep", np.nan)),
        "validationStep": float(_get(obstacle, "validationStep", np.nan)),
        "environment": np.asarray(objects, dtype=object),
    }


def _save_result(
    output_file,
    cfg,
    obstacle,
    q_start,
    targets_world,
    target_rpy_world,
    segment_results,
    combined_raw_path,
    combined_final_path,
    combined_uniform_trajectory,
    combined_gif_path,
    combined_time,
    combined_q,
    combined_dq,
    combined_ddq,
    combined_validation,
    waypoint_position_errors,
    gif_file,
):
    try:
        from scipy.io import savemat
    except ImportError:
        raise ImportError("SciPy is required to save the continuous-target MAT result.")

    output_file = os.path.abspath(os.path.expanduser(str(output_file)))
    output_directory = os.path.dirname(output_file)
    if output_directory and not os.path.isdir(output_directory):
        os.makedirs(output_directory)

    config_mapping = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    config_mapping.pop("robot", None)

    payload = {
        "config": _plain_value(config_mapping),
        "obstacle": _plain_value(_obstacle_snapshot(obstacle)),
        "qStart": np.asarray(q_start, dtype=float),
        "targetsWorld": np.asarray(targets_world, dtype=float),
        "targetRPYWorld": np.asarray(target_rpy_world, dtype=float),
        "segmentResults": np.asarray(
            [_plain_value(result) for result in segment_results], dtype=object
        ),
        "combinedRawPath": np.asarray(combined_raw_path, dtype=float),
        "combinedFinalPath": np.asarray(combined_final_path, dtype=float),
        "combinedUniformTrajectory": np.asarray(combined_uniform_trajectory, dtype=float),
        "combinedGifPath": np.asarray(combined_gif_path, dtype=float),
        "combinedTime": np.asarray(combined_time, dtype=float).reshape(-1),
        "combinedQ": np.asarray(combined_q, dtype=float),
        "combinedDQ": np.asarray(combined_dq, dtype=float),
        "combinedDDQ": np.asarray(combined_ddq, dtype=float),
        "combinedValidation": _plain_value(combined_validation),
        "waypointPositionErrors": np.asarray(waypoint_position_errors, dtype=float),
        "gifFile": str(gif_file or ""),
        "qDesiredRef": {
            "Time": np.asarray(combined_time, dtype=float).reshape(-1),
            "Data": np.asarray(combined_q, dtype=float),
            "Name": "qDesiredRef",
        },
        "dqDesiredRef": {
            "Time": np.asarray(combined_time, dtype=float).reshape(-1),
            "Data": np.asarray(combined_dq, dtype=float),
            "Name": "dqDesiredRef",
        },
        "ddqDesiredRef": {
            "Time": np.asarray(combined_time, dtype=float).reshape(-1),
            "Data": np.asarray(combined_ddq, dtype=float),
            "Name": "ddqDesiredRef",
        },
    }
    savemat(output_file, payload, do_compression=True, long_field_names=True)
    return output_file


def _save_failure(
    failure_file,
    cfg,
    obstacle,
    q_start,
    targets_world,
    target_rpy_world,
    segment_results,
    segment_index,
    segment_result,
):
    try:
        from scipy.io import savemat
    except ImportError:
        return None

    failure_file = os.path.abspath(os.path.expanduser(str(failure_file)))
    folder = os.path.dirname(failure_file)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)

    config_mapping = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    config_mapping.pop("robot", None)
    savemat(
        failure_file,
        {
            "config": _plain_value(config_mapping),
            "obstacle": _plain_value(_obstacle_snapshot(obstacle)),
            "qStart": np.asarray(q_start, dtype=float),
            "targetsWorld": np.asarray(targets_world, dtype=float),
            "targetRPYWorld": np.asarray(target_rpy_world, dtype=float),
            "segmentResults": np.asarray(
                [_plain_value(result) for result in segment_results], dtype=object
            ),
            "failedSegmentIndex": int(segment_index + 1),
            "failedSegmentResult": _plain_value(segment_result),
        },
        do_compression=True,
        long_field_names=True,
    )
    return failure_file


def main():
    rospy.init_node("test_continuous_world_targets", anonymous=False)

    default_targets = [
        [0.20, 0.10, 0.45],
        [0.30, -0.10, 0.45],
        [0.40, 0.10, 0.45],
        [0.20, 0.40, 0.45],
        [0.20, 0.10, 0.15],
    ]

    mounting_mode = str(rospy.get_param("~mounting_mode", "pedestal"))
    base_xyz = _vector_param("~base_xyz_world", [0.0, -0.2, 0.93])
    base_rpy_deg = _vector_param("~base_rpy_deg", [0.0, 180.0, 90.0])
    targets_world = _matrix_param("~targets_world", default_targets, columns=3)

    raw_target_rpy = np.asarray(
        rospy.get_param("~target_rpy_deg", [-90.0, 0.0, 0.0]), dtype=float
    )
    if raw_target_rpy.ndim == 1:
        if raw_target_rpy.size != 3:
            raise ValueError("~target_rpy_deg must contain 3 values or be N x 3.")
        target_rpy_world = np.repeat(
            np.deg2rad(raw_target_rpy.reshape(1, 3)), targets_world.shape[0], axis=0
        )
    else:
        target_rpy_world = np.deg2rad(
            _matrix_param("~target_rpy_deg", raw_target_rpy.tolist(), columns=3)
        )
        if target_rpy_world.shape[0] != targets_world.shape[0]:
            raise ValueError("Per-target RPY row count must equal targets_world row count.")

    create_gif = bool(rospy.get_param("~create_gif", True))
    gif_stride = int(rospy.get_param("~gif_stride", 5))
    if gif_stride < 1:
        raise ValueError("~gif_stride must be a positive integer.")

    output_file = str(
        rospy.get_param(
            "~output_file",
            os.path.join(os.path.expanduser("~"), "rrt_connect_outputs", "continuous_world_targets_result.mat"),
        )
    )
    failure_file = str(
        rospy.get_param(
            "~failure_file",
            os.path.join(os.path.expanduser("~"), "rrt_connect_outputs", "continuous_world_targets_failed.mat"),
        )
    )
    gif_file_requested = str(
        rospy.get_param(
            "~gif_file",
            os.path.join(os.path.expanduser("~"), "rrt_connect_outputs", "continuous_world_targets.gif"),
        )
    )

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
    print("parallel pool: {}".format(pool_report))

    obstacle = obstacle_create(cfg)
    # 实机时必须替换为驱动器反馈的当前六关节角。
    q_start = np.asarray(cfg.qPlanningStart, dtype=float).reshape(-1)

    start_valid, start_detail = rrt_state_valid(q_start, obstacle)
    if not start_valid:
        raise RuntimeError(
            "The configured planning start is invalid: {}".format(
                _get(start_detail, "reason", "unknown")
            )
        )
    validate_world_frame_contract(cfg, obstacle, q_start)

    print("Five continuous world target positions / m:")
    for index, target in enumerate(targets_world):
        print("  {:02d}: [{:.4f}, {:.4f}, {:.4f}]".format(index + 1, target[0], target[1], target[2]))

    number_of_targets = int(targets_world.shape[0])
    planning_options = {"randomSeed": int(cfg.ik.randomSeed)}

    segment_results = []
    combined_raw_path = q_start.reshape(1, -1)
    combined_final_path = q_start.reshape(1, -1)
    combined_uniform_trajectory = q_start.reshape(1, -1)
    combined_gif_path = q_start.reshape(1, -1)
    combined_time = np.asarray([0.0], dtype=float)
    combined_q = q_start.reshape(1, -1)
    combined_dq = np.zeros((1, int(cfg.nq)), dtype=float)
    combined_ddq = np.zeros((1, int(cfg.nq)), dtype=float)
    q_current = q_start.copy()

    for segment_index in range(number_of_targets):
        target_transform = pose_matrix_from_xyz_rpy(
            targets_world[segment_index, :],
            target_rpy_world[segment_index, :],
        )

        print(
            "\nPlanning segment {}/{} to [{:.4f} {:.4f} {:.4f}] m".format(
                segment_index + 1,
                number_of_targets,
                targets_world[segment_index, 0],
                targets_world[segment_index, 1],
                targets_world[segment_index, 2],
            )
        )

        segment_result = plan_world_target_rrt(
            cfg,
            obstacle,
            q_current,
            target_transform,
            planning_options,
        )
        segment_results.append(segment_result)

        if not bool(segment_result.success):
            saved_failure = _save_failure(
                failure_file,
                cfg,
                obstacle,
                q_start,
                targets_world,
                target_rpy_world,
                segment_results,
                segment_index,
                segment_result,
            )
            if saved_failure:
                print("Failure snapshot saved: {}".format(saved_failure))
            raise RuntimeError(
                "Segment {} failed: {}".format(segment_index + 1, segment_result.reason)
            )

        segment_q = np.asarray(segment_result.q, dtype=float)
        segment_dq = np.asarray(segment_result.dq, dtype=float)
        segment_ddq = np.asarray(segment_result.ddq, dtype=float)
        segment_time_local = np.asarray(segment_result.time, dtype=float).reshape(-1)
        if (
            segment_q.ndim != 2
            or segment_q.shape != segment_dq.shape
            or segment_q.shape != segment_ddq.shape
            or segment_q.shape[0] != segment_time_local.size
            or segment_q.shape[1] != int(cfg.nq)
        ):
            raise AssertionError("Segment time/q/dq/ddq dimensions are inconsistent.")
        if segment_time_local.size < 2 or abs(float(segment_time_local[0])) > 1.0e-12:
            raise AssertionError("Every segment trajectory must start at local time zero.")
        if np.max(np.abs(combined_q[-1, :] - segment_q[0, :])) > 1.0e-10:
            raise AssertionError("Segment start does not equal the previous segment endpoint.")

        combined_raw_path = _append_without_duplicate(combined_raw_path, segment_result.rawPath)
        combined_final_path = _append_without_duplicate(combined_final_path, segment_result.finalPath)
        combined_uniform_trajectory = _append_without_duplicate(
            combined_uniform_trajectory, segment_q
        )

        time_offset = float(combined_time[-1])
        combined_time = np.concatenate((combined_time, segment_time_local[1:] + time_offset))
        combined_q = np.vstack((combined_q, segment_q[1:, :]))
        combined_dq = np.vstack((combined_dq, segment_dq[1:, :]))
        combined_ddq = np.vstack((combined_ddq, segment_ddq[1:, :]))

        segment_gif_path = segment_q[::gif_stride, :]
        if np.max(np.abs(segment_gif_path[-1, :] - segment_q[-1, :])) > 1.0e-12:
            segment_gif_path = np.vstack((segment_gif_path, segment_q[-1, :]))
        combined_gif_path = _append_without_duplicate(combined_gif_path, segment_gif_path)

        q_current = segment_q[-1, :].copy()
        print(
            "Segment {} success: computation {:.3f} s, execution {:.3f} s".format(
                segment_index + 1,
                float(segment_result.computationTime),
                float(segment_time_local[-1]),
            )
        )

    combined_path_valid, combined_validation = rrt_validate_path(
        combined_uniform_trajectory,
        obstacle,
    )
    if not combined_path_valid:
        raise AssertionError(
            "Combined trajectory validation failed: {}".format(
                _get(combined_validation, "reason", "unknown")
            )
        )

    if combined_time.size < 2 or np.any(np.diff(combined_time) <= 0.0):
        raise AssertionError("Combined time must be strictly increasing.")
    if not (
        combined_q.shape == combined_dq.shape == combined_ddq.shape
        and combined_q.shape[0] == combined_time.size
    ):
        raise AssertionError("Combined time/q/dq/ddq dimensions are inconsistent.")

    waypoint_position_errors = np.zeros(number_of_targets, dtype=float)
    for segment_index, segment_result in enumerate(segment_results):
        final_fk = e03_fk(cfg, np.asarray(segment_result.q, dtype=float)[-1, :])
        waypoint_position_errors[segment_index] = float(
            np.linalg.norm(
                np.asarray(final_fk.positionWorld, dtype=float).reshape(3)
                - targets_world[segment_index, :]
            )
        )

    generated_gif = ""
    if create_gif:
        default_view_angle = np.asarray(cfg.visualization.viewAngle, dtype=float).reshape(-1)
        if default_view_angle.size != 2:
            default_view_angle = np.asarray([-45.0, 25.0], dtype=float)
        gif_view_azimuth = float(rospy.get_param("~gif_view_azimuth", float(default_view_angle[0])))
        gif_view_elevation = float(rospy.get_param("~gif_view_elevation", float(default_view_angle[1])))
        gif_options = {
            "frameRate": float(rospy.get_param("~gif_frame_rate", 20.0)),
            "maxAnimationJointStep": float(
                rospy.get_param("~max_animation_joint_step", np.deg2rad(2.0))
            ),
            "viewAngle": [gif_view_azimuth, gif_view_elevation],
            "livePause": bool(rospy.get_param("~gif_live_pause", False)),
            "showEnvironment": True,
            "showWorkspaceEnvelope": bool(rospy.get_param("~gif_show_workspace_envelope", True)),
            "showHarvestWorkspace": bool(rospy.get_param("~gif_show_harvest_workspace", True)),
            "viewMode": str(rospy.get_param("~gif_view_mode", "global")),
            "globalSceneMarginRatio": float(rospy.get_param("~gif_global_scene_margin_ratio", 0.10)),
            "showWindow": bool(rospy.get_param("~gif_show_window", False)),
            "gifFile": os.path.abspath(os.path.expanduser(gif_file_requested)),
        }
        generated_gif, _ = gif_create(
            cfg,
            obstacle,
            combined_raw_path,
            combined_gif_path,
            gif_options,
        )

    saved_file = _save_result(
        output_file,
        cfg,
        obstacle,
        q_start,
        targets_world,
        target_rpy_world,
        segment_results,
        combined_raw_path,
        combined_final_path,
        combined_uniform_trajectory,
        combined_gif_path,
        combined_time,
        combined_q,
        combined_dq,
        combined_ddq,
        combined_validation,
        waypoint_position_errors,
        generated_gif,
    )

    print("\nContinuous planning succeeded for all {} targets.".format(number_of_targets))
    print("Maximum waypoint position error: {:.6e} m".format(float(np.max(waypoint_position_errors))))
    print("Combined execution duration: {:.6f} s".format(float(combined_time[-1])))
    print("Combined control samples: {}".format(int(combined_time.size)))
    print("Result MAT: {}".format(saved_file))
    if generated_gif:
        print("GIF: {}".format(generated_gif))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        rospy.logerr("Continuous-world-target integration test failed: %s", str(exc))
        raise
    finally:
        try:
            shutdown_rrt_parallel_pool(wait=False)
        except Exception:
            pass
