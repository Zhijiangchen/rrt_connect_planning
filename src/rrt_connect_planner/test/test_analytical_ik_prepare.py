# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import shutil
import tempfile
import unittest

from rrt_connect_planner.analytical_ik_prepare import prepare_e03_analytical_ik
from rrt_connect_planner.config_node import ConfigNode


class AnalyticalPrepareTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.cfg = ConfigNode()
        self.cfg.nq = 6
        self.cfg.baseName = 'base'
        self.cfg.eeName = 'tcp'
        self.cfg.flangeName = 'flange'
        self.cfg.robot = ConfigNode.from_mapping({'urdf_path':'/tmp/nonexistent.urdf'})
        self.cfg.ik = ConfigNode.from_mapping({
            'analyticalFunctionName':'e03_analytical_ik_generated',
            'analyticalPreparationBackend':'python_module',
            'analyticalPythonGeneratorCommand':[],
        })

    def tearDown(self):
        shutil.rmtree(self.folder)

    def test_reuse_python_module(self):
        path = os.path.join(self.folder,'e03_analytical_ik_generated.py')
        with open(path,'w') as stream:
            stream.write('def solve(target, initial_guess=None, cfg=None):\n')
            stream.write('    return [[0,0,0,0,0,0]]\n')
        report = prepare_e03_analytical_ik(
            self.cfg,self.folder,False,'python_module')
        self.assertTrue(report.success)
        self.assertTrue(report.reusedExisting)
        self.assertTrue(report.pythonDirectCallable)


if __name__ == '__main__':
    unittest.main()
