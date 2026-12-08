# -*- coding: utf-8 -*-
from __future__ import absolute_import

# Pure Python / NumPy core.
from .config_node import ConfigNode
from .analytical_ik_prepare import (
    prepare_au_i5_analytical_ik,
    prepare_e03_analytical_ik,
)
from .analytical_ik_moveit import (
    MoveItIKFastServiceSolver,
    make_moveit_ikfast_solver,
)
from .ros_conversions import (
    matrix_to_pose_components,
    normalize_quaternion_xyzw,
    pose_components_to_matrix,
    quaternion_xyzw_to_rotation,
    reorder_joint_positions,
    rotation_to_quaternion_xyzw,
    rpy_to_quaternion_xyzw,
    validate_trajectory_arrays,
)
from .prepare_rrt_parallel_pool import (
    get_rrt_parallel_pool,
    prepare_rrt_parallel_pool,
    shutdown_rrt_parallel_pool,
)
from .rrt_planning_budgeted import rrt_planning_budgeted
from .rrt_planning_portfolio import rrt_planning_portfolio
from .rrt_safe_cubic_bspline import rrt_safe_cubic_bspline
from .rrt_bspline_smooth import rrt_bspline_smooth
from .resample_toppra_for_control import resample_toppra_for_control
from .trajectory_time_parameterization import (
    trajectory_time_parameterization,
)
from .trajectory_time_parameterization_bspline import (
    trajectory_time_parameterization_bspline,
)
from .trajectory_time_parameterization_polyline_safe import (
    trajectory_time_parameterization_polyline_safe,
)
from .trajectory_time_parameterization_toppra import (
    trajectory_time_parameterization_toppra,
)
from .visualization import (
    gif_create,
    show_RRT_test_scene,
    show_goal_workspace_volume,
    show_harvest_workspace,
    show_rrt_test_scene,
)
from .trajectory_planner_fast import (
    align_timed_trajectory_to_control_grid,
    apply_default_options as apply_fast_trajectory_defaults,
    make_search_obstacle,
    normalize_trajectory_output,
    plan_rrt_trajectory_fast,
)
from .metric import (
    RRT_Distance,
    RRT_PathLength,
    path_length,
    weighted_distance,
)
from .path_validation import (
    RRT_ObstacleFree,
    RRT_ValidatePath,
    rrt_obstacle_free,
    rrt_validate_path,
)
from .planner_dependencies import (
    MissingPlannerDependency,
)
from .planner_types import (
    PlanResult,
    PlannerConfig,
)
from .rrt_connect import RRTConnectPlanner
from .sampling import (
    RRT_sample,
    make_random_state,
    rrt_sample,
)
from .shortcut import (
    RRT_ShortcutPath,
    rrt_shortcut_path,
    shortcut_path,
)
from .steering import (
    RRT_Steer,
    rrt_steer,
)
from .tree import (
    RRT_Nearest,
    RRT_TracePath,
    Tree,
    rrt_nearest,
    rrt_trace_path,
)
from .workspace_checks import (
    check_goal_workspace,
)
from .world_target_planner import (
    apply_world_target_defaults,
    build_automatic_guide_configurations,
    degree_to_method,
    empty_trajectory,
    initialize_result,
    joint_motion_time_lower_bound,
    make_fast_options,
    plan_goal_candidate_portfolio,
    plan_world_target_rrt,
    prioritize_base_branches,
    select_diverse_goal_portfolio,
)

PINOCCHIO_AVAILABLE = False
PINOCCHIO_IMPORT_ERROR = ""

try:
    from .collision_backend import (
        collision_backend_check,
    )
    from .collision_fast_mode import (
        prepare_collision_fast_mode,
        prepareCollisionFastMode,
    )
    from .e03_config import (
        apply_robot_joint_limits,
        config_summary,
        e03_config,
        load_config_yaml,
        pose_from_xyz_rpy,
        refresh_allowed_base_contact_objects,
        validate_config,
    )
    from .forward_kinematics import (
        au_i5_fk,
        e03_fk,
    )
    from .inverse_kinematics import (
        apply_defaults as apply_ik_defaults,
        au_i5_ik,
        create_attempt_schedule,
        create_seeds,
        create_target_transforms,
        e03_ik,
        halton_samples,
        pinocchio_iterative_ik,
    )
    from .kinematics_utils import (
        matrix_to_se3,
        pose_matrix_from_xyz_rpy,
        rotation_angle_error,
        rotation_to_rpy,
        se3_to_matrix,
        validate_homogeneous_transform,
    )
    from .obstacle_environment import (
        ObstacleEnvironment,
        obstacle_create,
        resolve_world_pose,
        validate_safety_margin,
        validate_size,
    )
    from .robot_model import (
        RobotModelBundle,
        load_aubo_robot,
        load_e03_robot,
        print_model_details,
    )
    from .state_validity import (
        RRT_StateValid,
        rrt_state_valid,
    )
    from .workspace_analysis import (
        assess_harvest_workspace_prior,
        suggest_base_placement,
        validate_world_frame_contract,
    )

    PINOCCHIO_AVAILABLE = True

except ImportError as exc:
    PINOCCHIO_IMPORT_ERROR = str(exc)


__all__ = [
    "ConfigNode",
    "PlannerConfig",
    "PlanResult",
    "RRTConnectPlanner",
    "MissingPlannerDependency",
    "normalize_quaternion_xyzw",
    "quaternion_xyzw_to_rotation",
    "rotation_to_quaternion_xyzw",
    "rpy_to_quaternion_xyzw",
    "pose_components_to_matrix",
    "matrix_to_pose_components",
    "reorder_joint_positions",
    "validate_trajectory_arrays",
    "prepare_e03_analytical_ik",
    "prepare_au_i5_analytical_ik",
    "MoveItIKFastServiceSolver",
    "make_moveit_ikfast_solver",
    "prepare_rrt_parallel_pool",
    "get_rrt_parallel_pool",
    "shutdown_rrt_parallel_pool",
    "rrt_planning_budgeted",
    "rrt_planning_portfolio",
    "rrt_safe_cubic_bspline",
    "rrt_bspline_smooth",
    "resample_toppra_for_control",
    "trajectory_time_parameterization",
    "trajectory_time_parameterization_polyline_safe",
    "trajectory_time_parameterization_bspline",
    "trajectory_time_parameterization_toppra",
    "show_rrt_test_scene",
    "show_RRT_test_scene",
    "show_harvest_workspace",
    "show_goal_workspace_volume",
    "gif_create",
    "plan_rrt_trajectory_fast",
    "apply_fast_trajectory_defaults",
    "make_search_obstacle",
    "normalize_trajectory_output",
    "align_timed_trajectory_to_control_grid",

    "weighted_distance",
    "path_length",
    "RRT_Distance",
    "RRT_PathLength",
    "rrt_steer",
    "RRT_Steer",
    "rrt_sample",
    "RRT_sample",
    "make_random_state",
    "Tree",
    "rrt_nearest",
    "rrt_trace_path",
    "RRT_Nearest",
    "RRT_TracePath",
    "rrt_obstacle_free",
    "rrt_validate_path",
    "RRT_ObstacleFree",
    "RRT_ValidatePath",
    "rrt_shortcut_path",
    "RRT_ShortcutPath",
    "shortcut_path",

    "check_goal_workspace",
    "plan_world_target_rrt",
    "apply_world_target_defaults",
    "select_diverse_goal_portfolio",
    "prioritize_base_branches",
    "joint_motion_time_lower_bound",
    "build_automatic_guide_configurations",
    "make_fast_options",
    "plan_goal_candidate_portfolio",
    "initialize_result",
    "empty_trajectory",
    "degree_to_method",

    "PINOCCHIO_AVAILABLE",
    "PINOCCHIO_IMPORT_ERROR",
]

if PINOCCHIO_AVAILABLE:
    __all__.extend(
        [
            "RobotModelBundle",
            "load_e03_robot",
            "load_aubo_robot",
            "print_model_details",
            "e03_config",
            "load_config_yaml",
            "validate_config",
            "config_summary",
            "apply_robot_joint_limits",
            "pose_from_xyz_rpy",
            "refresh_allowed_base_contact_objects",
            "e03_fk",
            "au_i5_fk",
            "e03_ik",
            "au_i5_ik",
            "apply_ik_defaults",
            "create_attempt_schedule",
            "create_seeds",
            "create_target_transforms",
            "halton_samples",
            "pinocchio_iterative_ik",
            "matrix_to_se3",
            "pose_matrix_from_xyz_rpy",
            "rotation_angle_error",
            "rotation_to_rpy",
            "se3_to_matrix",
            "validate_homogeneous_transform",
            "ObstacleEnvironment",
            "obstacle_create",
            "collision_backend_check",
            "prepare_collision_fast_mode",
            "prepareCollisionFastMode",
            "rrt_state_valid",
            "RRT_StateValid",
            "resolve_world_pose",
            "validate_size",
            "validate_safety_margin",
            "validate_world_frame_contract",
            "assess_harvest_workspace_prior",
            "suggest_base_placement",
        ]
    )
