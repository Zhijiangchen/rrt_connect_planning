#!/usr/bin/env bash
set -euo pipefail

if [ "${ROS_DISTRO:-}" != "noetic" ]; then
  echo "This fix is intended for ROS Noetic/Python3. Current ROS_DISTRO=${ROS_DISTRO:-unset}" >&2
fi

python3 -m pip install --no-cache-dir --force-reinstall \
  'numpy==1.23.5' \
  'scipy==1.10.1' \
  'trimesh<4'

python3 - <<'PY'
import numpy as np
import scipy
print('numpy:', np.__version__, np.__file__)
print('scipy:', scipy.__version__, scipy.__file__)
print('has np.typeDict:', hasattr(np, 'typeDict'))
import trimesh
print('trimesh:', trimesh.__version__, trimesh.__file__)
PY
