#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
from __future__ import print_function
import os
print('DISPLAY = {}'.format(os.environ.get('DISPLAY', '')))
print('XAUTHORITY = {}'.format(os.environ.get('XAUTHORITY', '')))
try:
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.destroy()
    print('Tk/X11 connection: OK')
except Exception as exc:
    print('Tk/X11 connection: FAILED: {}'.format(exc))
    raise SystemExit(2)
try:
    import matplotlib
    matplotlib.use('TkAgg', force=True)
    import matplotlib.pyplot as plt
    fig = plt.figure()
    plt.close(fig)
    print('Matplotlib TkAgg figure: OK')
except Exception as exc:
    print('Matplotlib TkAgg figure: FAILED: {}'.format(exc))
    raise SystemExit(3)
PY
