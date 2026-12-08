cmake_minimum_required(VERSION 3.0.2)
project(rrt_connect_planner)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  geometry_msgs
  moveit_msgs
  rospy
  rrt_connect_msgs
  sensor_msgs
  trajectory_msgs
  visualization_msgs
)

# 安装 src/rrt_connect_planner 下的 Python 模块。
# config_node.py、robot_model.py、e03_config.py、forward_kinematics.py、
# inverse_kinematics.py、kinematics_utils.py、collision_utils.py、
# obstacle_environment.py、collision_backend.py、state_validity.py、
# metric.py、steering.py、sampling.py、tree.py、path_validation.py、
# shortcut.py、edge_validator.py、rrt_connect.py、planner_types.py、
# workspace_analysis.py、world_target_planner.py、planner_dependencies.py、
# collision_fast_mode.py、workspace_checks.py（真实工作空间几何检查）、
# ros_conversions.py（ROS位姿/轨迹纯NumPy合同）、trajectory_planner_fast.py、
# analytical_ik_prepare.py、analytical_ik_moveit.py、rrt_portfolio.py、
# bspline_smoothing.py、time_parameterization.py、control_resampling.py、
# prepare_rrt_parallel_pool.py、rrt_planning_budgeted.py、
# rrt_planning_portfolio.py、rrt_safe_cubic_bspline.py、
# rrt_bspline_smooth.py、resample_toppra_for_control.py、
# trajectory_time_parameterization.py、
# trajectory_time_parameterization_polyline_safe.py、
# trajectory_time_parameterization_bspline.py、
# trajectory_time_parameterization_toppra.py、
# visualization/__init__.py、visualization/common.py、
# visualization/show_rrt_test_scene.py、
# visualization/show_harvest_workspace.py、
# visualization/show_goal_workspace_volume.py、visualization/gif_create.py
# 都由 setup.py 自动包含。
catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS
  actionlib
  geometry_msgs
  moveit_msgs
  rospy
  rrt_connect_msgs
  sensor_msgs
  trajectory_msgs
  visualization_msgs
)

# 这里只安装可被 rosrun/roslaunch 直接执行的脚本。
catkin_install_python(
  PROGRAMS
    scripts/rrt_connect_action_server.py
    scripts/test_e03_config.py
    scripts/test_e03_fk.py
    scripts/test_e03_ik.py
    scripts/test_obstacle_create.py
    scripts/test_rrt_state_valid.py
    scripts/test_rrt_path_functions.py
    scripts/test_world_frame_contract.py
    scripts/test_harvest_workspace_prior.py
    scripts/prepare_e03_analytical_ik.py
    scripts/integration_tests/test_goal_workspace_feasibility.py
    scripts/integration_tests/test_single_world_target_trajectory.py
    scripts/integration_tests/test_continuous_world_targets.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# 安装所有参数和 launch 文件。
install(
  DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
