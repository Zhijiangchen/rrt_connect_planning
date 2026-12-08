# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import unittest

import numpy as np

from rrt_connect_planner.e03_config import e03_config


class E03ConfigTest(unittest.TestCase):
    def setUp(self):
        package_root = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                os.pardir,
            )
        )
        self.yaml_path = os.path.join(
            package_root,
            "config",
            "e03_config.yaml",
        )

    def test_parameter_only_configuration(self):
        cfg = e03_config(
            yaml_path=self.yaml_path,
            load_robot_model=False,
            validate=True,
        )

        self.assertEqual(cfg.nq, 6)
        self.assertEqual(cfg.mountingMode, "pedestal")
        self.assertEqual(cfg.collision.backend, "pinocchio_hppfcl")

        np.testing.assert_allclose(
            cfg.qdPlanMax,
            0.60 * cfg.qdMax,
        )
        np.testing.assert_allclose(
            cfg.qddSoftMax,
            cfg.qdPlanMax / cfg.velocityRampTime,
        )
        np.testing.assert_allclose(
            cfg.trajectory.sampleTime,
            cfg.controlPeriod,
        )

    def test_table_mode_disables_pedestal_collision(self):
        cfg = e03_config(
            mounting_mode="table",
            yaml_path=self.yaml_path,
            load_robot_model=False,
            validate=True,
        )

        self.assertFalse(cfg.collision.usePedestal)
        self.assertEqual(
            cfg.collision.allowedBaseContactObjects,
            ["table"],
        )


if __name__ == "__main__":
    unittest.main()
