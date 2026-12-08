#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import argparse
import json
import sys

from rrt_connect_planner import e03_config, prepare_e03_analytical_ik


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['python_module','moveit_ikfast_plugin'], default=None)
    parser.add_argument('--output-folder', default=None)
    parser.add_argument('--force-regenerate', action='store_true')
    parser.add_argument('--mounting-mode', default='pedestal')
    parser.add_argument('--config-file', default=None)
    args = parser.parse_args()

    cfg = e03_config(
        mounting_mode=args.mounting_mode,
        yaml_path=args.config_file,
        load_robot_model=True,
    )
    report = prepare_e03_analytical_ik(
        cfg,
        output_folder=args.output_folder,
        force_regenerate=args.force_regenerate,
        backend=args.backend,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
    return 0 if report.success else 2


if __name__ == '__main__':
    sys.exit(main())
