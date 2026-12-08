# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import random
import time

import numpy as np

from .edge_validator import EdgeValidator
from .metric import path_length, weighted_distance
from .planner_types import PlanResult
from .resampler import resample_path
from .shortcut import shortcut_path
from .tree import Tree


TRAPPED = 0
ADVANCED = 1
REACHED = 2


class RRTConnectPlanner(object):
    def __init__(self, config):
        self.config = config

    @staticmethod
    def _within_bounds(state, lower_bounds, upper_bounds):
        state = np.asarray(state, dtype=float)
        return bool(
            np.all(state >= lower_bounds) and
            np.all(state <= upper_bounds)
        )

    def _sample(self, random_generator, lower_bounds, upper_bounds,
                bias_target):
        if random_generator.random() < self.config.goal_bias:
            return np.asarray(bias_target, dtype=float).copy()

        values = []
        for lower, upper in zip(lower_bounds, upper_bounds):
            values.append(random_generator.uniform(float(lower), float(upper)))
        return np.asarray(values, dtype=float)

    def _steer(self, q_near, q_target, weights):
        q_near = np.asarray(q_near, dtype=float)
        q_target = np.asarray(q_target, dtype=float)
        delta = q_target - q_near
        distance = weighted_distance(q_near, q_target, weights)

        if distance <= self.config.extend_step:
            return q_target.copy()

        if distance <= 1.0e-12:
            return q_near.copy()

        return q_near + delta * (self.config.extend_step / distance)

    def _extend(self, tree, target, weights, edge_validator):
        nearest_index, _ = tree.nearest(target, weights)
        q_near = tree.nodes[nearest_index].state
        q_new = self._steer(q_near, target, weights)

        if not edge_validator.is_edge_valid(q_near, q_new):
            return TRAPPED, nearest_index

        new_index = tree.add(q_new, nearest_index)

        if weighted_distance(q_new, target, weights) <= \
                self.config.connect_tolerance:
            return REACHED, new_index

        return ADVANCED, new_index

    def _connect(self, tree, target, weights, edge_validator,
                 should_stop):
        last_index = 0

        while True:
            if should_stop is not None and should_stop():
                return TRAPPED, last_index, True

            status, last_index = self._extend(
                tree, target, weights, edge_validator
            )

            if status != ADVANCED:
                return status, last_index, False

    @staticmethod
    def _merge_paths(tree_a, index_a, tree_b, index_b,
                     tree_a_is_start):
        path_a = tree_a.path_from_root(index_a)
        path_b = tree_b.path_from_root(index_b)

        if tree_a_is_start:
            return path_a + list(reversed(path_b))[1:]

        return path_b + list(reversed(path_a))[1:]

    def plan(self, start, goal, lower_bounds, upper_bounds, weights,
             state_validity_callback, allowed_planning_time=None,
             random_seed=None, simplify=True, should_stop=None,
             feedback_callback=None):
        result = PlanResult()
        start_time = time.time()

        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        lower_bounds = np.asarray(lower_bounds, dtype=float)
        upper_bounds = np.asarray(upper_bounds, dtype=float)
        weights = np.asarray(weights, dtype=float)

        dimension = len(start)
        if not (
            len(goal) == dimension and
            len(lower_bounds) == dimension and
            len(upper_bounds) == dimension and
            len(weights) == dimension
        ):
            result.error_code = PlanResult.INVALID_REQUEST
            result.message = "Input vector dimensions are inconsistent."
            return result

        if np.any(weights <= 0.0):
            result.error_code = PlanResult.INVALID_REQUEST
            result.message = "All distance weights must be positive."
            return result

        if not self._within_bounds(start, lower_bounds, upper_bounds):
            result.error_code = PlanResult.START_INVALID
            result.message = "Start state is outside joint limits."
            return result

        if not self._within_bounds(goal, lower_bounds, upper_bounds):
            result.error_code = PlanResult.GOAL_INVALID
            result.message = "Goal state is outside joint limits."
            return result

        edge_validator = EdgeValidator(
            state_validity_callback,
            self.config.max_joint_step,
            self.config.max_edge_samples,
        )

        if not edge_validator.is_state_valid(start):
            result.error_code = PlanResult.START_INVALID
            result.message = "Start state is invalid or in collision."
            return result

        if not edge_validator.is_state_valid(goal):
            result.error_code = PlanResult.GOAL_INVALID
            result.message = "Goal state is invalid or in collision."
            return result

        if allowed_planning_time is None or allowed_planning_time <= 0.0:
            allowed_planning_time = 5.0

        if random_seed is None:
            random_seed = self.config.random_seed

        random_generator = random.Random(int(random_seed))

        tree_a = Tree(start)
        tree_b = Tree(goal)
        tree_a_is_start = True

        for iteration in range(1, int(self.config.max_iterations) + 1):
            elapsed = time.time() - start_time

            if should_stop is not None and should_stop():
                result.error_code = PlanResult.PREEMPTED
                result.message = "Planning was preempted."
                break

            if elapsed >= float(allowed_planning_time):
                result.error_code = PlanResult.TIMEOUT
                result.message = "Planning time limit was reached."
                break

            q_bias = tree_b.nodes[0].state
            q_random = self._sample(
                random_generator, lower_bounds, upper_bounds, q_bias
            )

            status_a, index_a = self._extend(
                tree_a, q_random, weights, edge_validator
            )

            closest_distance = 0.0
            if status_a != TRAPPED:
                q_new = tree_a.nodes[index_a].state
                status_b, index_b, was_preempted = self._connect(
                    tree_b, q_new, weights, edge_validator, should_stop
                )

                if was_preempted:
                    result.error_code = PlanResult.PREEMPTED
                    result.message = "Planning was preempted."
                    break

                closest_distance = weighted_distance(
                    tree_b.nodes[index_b].state, q_new, weights
                )

                if status_b == REACHED:
                    raw_path = self._merge_paths(
                        tree_a, index_a, tree_b, index_b,
                        tree_a_is_start
                    )
                    result.raw_path = raw_path
                    result.final_path = [state.copy() for state in raw_path]
                    result.success = True
                    result.error_code = PlanResult.SUCCESS
                    result.message = "Path found."
                    result.statistics.iterations = iteration
                    break

            if feedback_callback is not None:
                if tree_a_is_start:
                    start_nodes = len(tree_a.nodes)
                    goal_nodes = len(tree_b.nodes)
                else:
                    start_nodes = len(tree_b.nodes)
                    goal_nodes = len(tree_a.nodes)

                feedback_callback(
                    iteration, start_nodes, goal_nodes, closest_distance
                )

            tree_a, tree_b = tree_b, tree_a
            tree_a_is_start = not tree_a_is_start

        if result.success:
            if simplify:
                result.final_path = shortcut_path(
                    result.final_path,
                    edge_validator,
                    random_generator,
                    self.config.shortcut_iterations,
                )

            result.final_path = resample_path(
                result.final_path,
                self.config.max_joint_step,
            )

            # Final full collision validation after post-processing.
            for index in range(len(result.final_path) - 1):
                if not edge_validator.is_edge_valid(
                    result.final_path[index],
                    result.final_path[index + 1],
                ):
                    result.success = False
                    result.error_code = PlanResult.PLANNING_FAILED
                    result.message = (
                        "Post-processed path failed collision validation."
                    )
                    result.final_path = []
                    break

        result.statistics.planning_time = time.time() - start_time
        result.statistics.state_checks = edge_validator.state_checks
        result.statistics.edge_checks = edge_validator.edge_checks
        result.statistics.raw_path_length = path_length(
            result.raw_path, weights
        )
        result.statistics.final_path_length = path_length(
            result.final_path, weights
        )

        if tree_a_is_start:
            result.statistics.start_tree_nodes = len(tree_a.nodes)
            result.statistics.goal_tree_nodes = len(tree_b.nodes)
        else:
            result.statistics.start_tree_nodes = len(tree_b.nodes)
            result.statistics.goal_tree_nodes = len(tree_a.nodes)

        if not result.success and not result.message:
            result.error_code = PlanResult.PLANNING_FAILED
            result.message = "No path was found."

        return result
