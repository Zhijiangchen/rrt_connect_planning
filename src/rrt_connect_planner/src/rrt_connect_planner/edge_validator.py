# -*- coding: utf-8 -*-
"""
RRT 状态/边检查适配器。

推荐新代码：

    validator = EdgeValidator.from_obstacle(obstacle)

    valid, detail = validator.validate_edge(
        q_from,
        q_to,
        start_already_valid=True,
        max_time=remaining_time,
    )

旧的简化构造方式仍保留，供尚未转换的 RRTConnectPlanner 使用：

    EdgeValidator(
        state_validity_callback,
        max_joint_step,
        max_edge_samples,
    )
"""

from __future__ import absolute_import, division, print_function

import math
import time

import numpy as np

from .config_node import ConfigNode


class EdgeValidator(object):
    def __init__(
        self,
        state_validity_callback=None,
        max_joint_step=None,
        max_edge_samples=None,
        obstacle=None,
    ):
        self.obstacle = obstacle

        if obstacle is not None:
            self._state_validity_callback = (
                obstacle.is_state_valid
                if hasattr(
                    obstacle,
                    "is_state_valid",
                )
                else None
            )
            self.max_joint_step = float(
                np.max(
                    np.asarray(
                        obstacle.maxJointStep,
                        dtype=float,
                    )
                )
            )
            self.max_edge_samples = int(
                obstacle.maxEdgeSamples
            )
        else:
            self._state_validity_callback = (
                state_validity_callback
            )
            self.max_joint_step = float(
                max_joint_step
            )
            self.max_edge_samples = int(
                max_edge_samples
            )

        if self._state_validity_callback is None:
            raise ValueError(
                "A state-validity callback or obstacle is required."
            )

        self.state_checks = 0
        self.edge_checks = 0
        self.last_state_detail = None
        self.last_edge_detail = None

    @classmethod
    def from_obstacle(cls, obstacle):
        return cls(obstacle=obstacle)

    def is_state_valid(self, state):
        self.state_checks += 1

        response = self._state_validity_callback(
            np.asarray(
                state,
                dtype=float,
            ).reshape(-1)
        )

        if (
            isinstance(response, tuple)
            and len(response) == 2
        ):
            self.last_state_detail = response[1]
            return bool(response[0])

        self.last_state_detail = None
        return bool(response)

    def validate_edge(
        self,
        q_from,
        q_to,
        start_already_valid=False,
        max_time=float("inf"),
    ):
        self.edge_checks += 1

        if self.obstacle is not None:
            from .path_validation import (
                rrt_obstacle_free,
            )

            valid, detail = rrt_obstacle_free(
                q_from,
                q_to,
                self.obstacle,
                start_already_valid,
                max_time,
            )
            self.last_edge_detail = detail
            self.state_checks += int(
                detail.numberOfCheckedStates
            )
            return valid, detail

        # 尚未转换的旧规划器兼容路径：只按 max_joint_step 插值。
        start_time = time.time()
        q_from = np.asarray(
            q_from,
            dtype=float,
        ).reshape(-1)
        q_to = np.asarray(
            q_to,
            dtype=float,
        ).reshape(-1)
        delta = q_to - q_from

        detail = ConfigNode()
        detail.reason = ""
        detail.numberOfCheckedStates = 0
        detail.timedOut = False
        detail.elapsedTime = 0.0

        maximum_delta = float(
            np.max(np.abs(delta))
        )

        if maximum_delta <= 1.0e-12:
            if start_already_valid:
                detail.reason = (
                    "free_zero_length_edge"
                )
                self.last_edge_detail = detail
                return True, detail

            valid = self.is_state_valid(
                q_from
            )
            detail.numberOfCheckedStates = 1
            detail.reason = (
                "free_zero_length_edge"
                if valid
                else "invalid_zero_length_edge"
            )
            detail.elapsedTime = (
                time.time() - start_time
            )
            self.last_edge_detail = detail
            return valid, detail

        if self.max_joint_step <= 0.0:
            raise ValueError(
                "max_joint_step must be positive."
            )

        number_of_segments = int(
            math.ceil(
                maximum_delta
                / self.max_joint_step
            )
        )
        number_of_segments = max(
            1,
            number_of_segments,
        )

        if (
            number_of_segments + 1
            > self.max_edge_samples
        ):
            detail.reason = (
                "too_many_edge_samples"
            )
            self.last_edge_detail = detail
            return False, detail

        first_sample = (
            1 if start_already_valid else 0
        )

        for sample_index in range(
            first_sample,
            number_of_segments + 1,
        ):
            if (
                time.time() - start_time
                >= max_time
            ):
                detail.reason = (
                    "edge_check_time_budget_exceeded"
                )
                detail.timedOut = True
                detail.elapsedTime = (
                    time.time() - start_time
                )
                self.last_edge_detail = detail
                return False, detail

            alpha = (
                float(sample_index)
                / float(number_of_segments)
            )
            q_sample = (
                q_from + alpha * delta
            )

            detail.numberOfCheckedStates += 1
            if not self.is_state_valid(q_sample):
                detail.reason = (
                    "edge_not_collision_free"
                )
                detail.stateDetail = (
                    self.last_state_detail
                )
                detail.elapsedTime = (
                    time.time() - start_time
                )
                self.last_edge_detail = detail
                return False, detail

        detail.reason = "free"
        detail.elapsedTime = (
            time.time() - start_time
        )
        self.last_edge_detail = detail
        return True, detail

    def is_edge_valid(
        self,
        q_from,
        q_to,
        start_already_valid=False,
        max_time=float("inf"),
    ):
        valid, _ = self.validate_edge(
            q_from,
            q_to,
            start_already_valid,
            max_time,
        )
        return bool(valid)
