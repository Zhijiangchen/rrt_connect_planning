# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function


class PlannerConfig(object):
    def __init__(self):
        self.max_iterations = 10000
        self.extend_step = 0.1396263402
        self.connect_tolerance = 0.0349065850
        self.goal_bias = 0.10
        self.max_joint_step = 0.0174532925
        self.max_edge_samples = 1000
        self.random_seed = 1
        self.shortcut_iterations = 100
        self.sample_period = 0.01

    @classmethod
    def from_dict(cls, values):
        cfg = cls()
        for key, value in values.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg


class PlannerStatistics(object):
    def __init__(self):
        self.iterations = 0
        self.start_tree_nodes = 0
        self.goal_tree_nodes = 0
        self.state_checks = 0
        self.edge_checks = 0
        self.planning_time = 0.0
        self.raw_path_length = 0.0
        self.final_path_length = 0.0


class PlanResult(object):
    SUCCESS = 1
    INVALID_REQUEST = -1
    START_INVALID = -2
    GOAL_INVALID = -3
    TIMEOUT = -4
    PREEMPTED = -5
    PLANNING_FAILED = -6

    def __init__(self):
        self.success = False
        self.error_code = self.PLANNING_FAILED
        self.message = ""
        self.raw_path = []
        self.final_path = []
        self.statistics = PlannerStatistics()
