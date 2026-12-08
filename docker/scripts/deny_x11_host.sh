#!/usr/bin/env bash
set -euo pipefail
if command -v xhost >/dev/null 2>&1; then
  xhost -local:root >/dev/null 2>&1 || true
  xhost -SI:localuser:root >/dev/null 2>&1 || true
  echo "Removed local root X11 permission rules where supported."
fi
