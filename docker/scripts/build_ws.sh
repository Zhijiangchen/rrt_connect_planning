#!/usr/bin/env bash
set -euo pipefail

cd /ws
source "/opt/ros/${ROS_DISTRO}/setup.bash"

# elfin_description is a user/project package.  If it is not present yet,
# rosdep would fail although catkin can still build the message and Python packages.
SKIP_KEYS="elfin_description pinocchio hpp-fcl"

if command -v rosdep >/dev/null 2>&1; then
  rosdep init || true
  rosdep update || true
  rosdep install --from-paths src --ignore-src -r -y --skip-keys "${SKIP_KEYS}" || true
fi

catkin_make
source /ws/devel/setup.bash

echo "Workspace built for ROS_DISTRO=${ROS_DISTRO}"
