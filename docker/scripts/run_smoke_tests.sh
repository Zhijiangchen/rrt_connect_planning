#!/usr/bin/env bash
set -euo pipefail

cd /ws
source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f /ws/devel/setup.bash ]; then
  source /ws/devel/setup.bash
fi
export PYTHONPATH="/ws/src/rrt_connect_planner/src:${PYTHONPATH:-}"

python - <<'PY'
from __future__ import print_function
import sys
print('Python executable:', sys.executable)
print('Python version:', sys.version)

from rrt_connect_planner.ros_conversions import rpy_to_quaternion_xyzw
from rrt_connect_planner.prepare_rrt_parallel_pool import prepare_rrt_parallel_pool
from rrt_connect_planner.workspace_checks import segment_intersects_box

q = rpy_to_quaternion_xyzw([0.0, 0.0, 0.0])
assert len(q) == 4
assert segment_intersects_box([-2, 0, 0], [2, 0, 0], [1, 1, 1])
report = prepare_rrt_parallel_pool(1)
assert hasattr(report, 'to_dict') or isinstance(report, dict) or hasattr(report, 'available')
print('Core import/smoke tests OK')
PY

# Pure tests that do not require a real E03 URDF or hardware. Some tests may
# still depend on optional Pinocchio; failures here indicate a missing runtime package.
python -m unittest discover -s /ws/src/rrt_connect_planner/test -p 'test_step13_workspace_checks.py'
python -m unittest discover -s /ws/src/rrt_connect_planner/test -p 'test_step14_node_contract.py'
python -m unittest discover -s /ws/src/rrt_connect_planner/test -p 'test_step15_realtime_start_multi_target_contract.py'

echo "Smoke tests finished for ROS_DISTRO=${ROS_DISTRO}"
