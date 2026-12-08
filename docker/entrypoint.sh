#!/usr/bin/env bash
set -e

if [ -n "${ROS_DISTRO:-}" ] && [ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
fi

if [ -f "/ws/devel/setup.bash" ]; then
  source /ws/devel/setup.bash
fi

export PYTHONPATH="/ws/src/rrt_connect_planner/src:${PYTHONPATH:-}"
export ROS_PACKAGE_PATH="/ws/src:${ROS_PACKAGE_PATH:-}"

exec "$@"
