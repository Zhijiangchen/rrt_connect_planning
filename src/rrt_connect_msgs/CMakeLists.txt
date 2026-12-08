cmake_minimum_required(VERSION 3.0.2)
project(rrt_connect_msgs)

find_package(catkin REQUIRED COMPONENTS
  actionlib_msgs
  geometry_msgs
  message_generation
  sensor_msgs
  trajectory_msgs
)

add_action_files(
  DIRECTORY action
  FILES
    PlanJointPath.action
    PlanWorldTarget.action
)

generate_messages(
  DEPENDENCIES
    actionlib_msgs
    geometry_msgs
    sensor_msgs
    trajectory_msgs
)

catkin_package(
  CATKIN_DEPENDS
    actionlib_msgs
    geometry_msgs
    message_runtime
    sensor_msgs
    trajectory_msgs
)
