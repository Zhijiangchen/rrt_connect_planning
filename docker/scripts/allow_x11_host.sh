#!/usr/bin/env bash
set -euo pipefail

if ! command -v xhost >/dev/null 2>&1; then
  echo "xhost is not installed on the host. Install it first: sudo apt install x11-xserver-utils" >&2
  exit 1
fi

if [ -z "${DISPLAY:-}" ]; then
  echo "DISPLAY is empty on the host. Log into a graphical desktop or export DISPLAY first." >&2
  exit 1
fi

echo "Host DISPLAY=${DISPLAY}"
echo "Allowing local root/docker container access to this X server..."
xhost +SI:localuser:root >/dev/null 2>&1 || true
xhost +local:root >/dev/null

echo "X11 access enabled for local root containers."
echo "Next: make noetic-shell && /docker/scripts/check_x11_in_container.sh"
