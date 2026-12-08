cmake_minimum_required(VERSION 3.0.2)
project(rrt_connect_bringup)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  geometry_msgs
  rospy
  rrt_connect_msgs
  rrt_connect_planner
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS
    actionlib
    geometry_msgs
    rospy
    rrt_connect_msgs
    rrt_connect_planner
    sensor_msgs
)

catkin_install_python(
  PROGRAMS
    scripts/send_joint_goal.py
    scripts/send_world_target_goal.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(
  DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
