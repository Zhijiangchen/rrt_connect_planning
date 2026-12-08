#!/usr/bin/env bash
set -euo pipefail

CONFIG=/ws/src/rrt_connect_planner/config/e03_config.yaml
if [ ! -f "$CONFIG" ]; then
  echo "Config not found: $CONFIG" >&2
  exit 1
fi

# Python TOPP-RA availability under Melodic/Python2 is often the weak point.
# This keeps the planning pipeline testable by allowing the clearly-labelled
# B-spline quintic fallback.  Do not use this when you require true TOPP-RA.
python - <<'PY'
from __future__ import print_function
path = '/ws/src/rrt_connect_planner/config/e03_config.yaml'
with open(path, 'r') as f:
    text = f.read()
text = text.replace('preferTOPPRA: true', 'preferTOPPRA: true')
text = text.replace('requireTOPPRA: true', 'requireTOPPRA: false')
with open(path, 'w') as f:
    f.write(text)
print('Updated for Melodic compatibility:', path)
print('  preferTOPPRA: true')
print('  requireTOPPRA: false')
PY
