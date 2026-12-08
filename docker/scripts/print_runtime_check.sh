#!/usr/bin/env bash
set -euo pipefail

source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f /ws/devel/setup.bash ]; then
  source /ws/devel/setup.bash
fi

echo "ROS_DISTRO=${ROS_DISTRO}"
python --version
python - <<'PY'
from __future__ import print_function
mods = ['rospy', 'numpy', 'scipy', 'matplotlib', 'PIL', 'yaml', 'rospkg']
for name in mods:
    try:
        __import__(name)
        print('[OK]   ', name)
    except Exception as exc:
        print('[MISS] ', name, exc)
for name in ['pinocchio', 'hppfcl', 'toppra', 'trimesh']:
    try:
        module = __import__(name)
        version = getattr(module, '__version__', 'unknown')
        location = getattr(module, '__file__', 'built-in')
        print('[OK]   ', name, version, location)
    except Exception as exc:
        print('[MISS] ', name, exc)
try:
    import numpy as _np
    print('numpy version/file:', _np.__version__, _np.__file__)
    print('numpy has typeDict:', hasattr(_np, 'typeDict'))
except Exception as exc:
    print('numpy detail failed:', exc)
try:
    import scipy as _scipy
    print('scipy version/file:', _scipy.__version__, _scipy.__file__)
except Exception as exc:
    print('scipy detail failed:', exc)
PY
